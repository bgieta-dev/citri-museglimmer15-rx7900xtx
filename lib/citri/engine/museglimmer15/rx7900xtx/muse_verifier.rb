require_relative 'base'
require_relative 'muse_glimmer'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # Muse Glimmer target groups for DFlash2. Besides prompt batches, each group
  # records verification widths 2 to 8 as extra modes, numbered as Qwen4's
  # (and as CITRI_PROFILE_VERIFY_WIDTH selects them). The
  # residual stream entering each tapped layer is the drafter's feature.
  # Rows that fail verification leave K/V beyond the committed position,
  # which later rows overwrite: the sliding-window rings hold RING_SLACK
  # positions past the window for that.
  class MuseVerifierGraph < MuseGlimmer
    WIDTH_MODES = {2=>2, 3=>16, 4=>3, 5=>17, 6=>18, 7=>19, 8=>4}.freeze
    attr_reader :tap

    def verification_times(ctx, width) = prompt_times(ctx, *@verify.fetch(width))

    def self.groups(model, capacity, taps:, batch:, candidates:, sampling:)
      count = model.metadata.fetch('muse-glimmer.block_count')
      graphs = (0...count).step(LAYERS_PER_GROUP).map do |first|
        new(model, first...[first+LAYERS_PER_GROUP,count].min, capacity, batch: batch, taps: taps)
      end
      graphs << new(model, [], capacity, batch: 8, logits: true, greedy: false, candidates: candidates, sampling: sampling)
    end

    def initialize(model, layers, capacity, taps: [], **kwargs)
      @tap_layers = taps
      super(model, layers, capacity, **kwargs)
    end

    private

    def layer_input(h, layer)
      return unless @tap_layers.include?(layer)
      raise 'multiple feature taps in one group' if @tap
      @tap = h
    end

    def pinned_temporaries = super + [@tap].compact

    def relocate_extra_inputs(resolve)
      super
      @tap = resolve.call(@tap) if @tap
    end

    def build_prompt_schedule
      widest = @batch
      @verify = {}
      if widest >= 64
        # Verification schedules and their workspace stay in the resident
        # head of the arena; only the wide prompt schedule goes to the
        # tail that is evicted to host memory during decode.
        WIDTH_MODES.each_key do |width|
          @batch = width
          super
          @verify[width] = [@prompt_base, @prompt_params, @prompt_dispatches]
        end
        @resident_words = @words
        @batch = widest
        super
      else
        super
        main = [@prompt_base, @prompt_params, @prompt_dispatches]
        WIDTH_MODES.each_key do |width|
          @batch = width
          super
          @verify[width] = [@prompt_base, @prompt_params, @prompt_dispatches]
        end
        @batch = widest
        @prompt_base, @prompt_params, @prompt_dispatches = main
      end
    end

    def relocate_extra_schedules(resolve)
      super
      @verify.each_value do |schedule|
        schedule[1] = schedule[1].unpack('L*').map(&resolve).pack('L*')
        schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      end
    end

    def upload_extra_parameters(arena)
      super
      @verify.each_value { |base, data, _| arena[base*4, data.bytesize] = data }
    end

    def record_extra_schedules(ctx, previous, readback)
      super
      @verify.each do |width, (_, _, dispatches)|
        Compute.check(Compute.begin_extra(ctx, WIDTH_MODES.fetch(width)-2))
        record_prompt_rows(ctx, previous, width, dispatches)
        Compute.output(ctx, @output*4, width*@output_size*4) if readback
        Compute.check(Compute.finish(ctx))
      end
    end
  end

  # The target side of DFlash2: prompt batches, scalar steps and verification,
  # and the feature rows of the last run. With a lifetime (the server's), the
  # contexts outlive the block, and the verifier tracks the tokens whose K/V
  # it holds so that the prompt cache can save, restore and rewind them:
  # full-attention K/V by absolute position, the sliding-window rings as
  # state snapshots.
  class MuseVerifier
    attr_reader :position, :device, :batch, :tokens

    # The encoder whose image tokens (negative IDs, see Images) prompts may
    # contain, and the token that stands for them in the penalty history.
    # Muse Glimmer gives image tokens consecutive positions, as text.
    def set_images(images, token)
      @images, @image_token = images, token
    end

    def self.open(model, capacity, taps:, batch:, candidates:, sampling:, gpu_index: nil, lifetime: nil)
      graphs = MuseVerifierGraph.groups(model, capacity, taps: taps, batch: batch, candidates: candidates, sampling: sampling)
      rows = Weights::MappedRows.new(model.path, model.tensors.fetch('token_embd.weight'))
      lifetime&.defer { rows.close }
      bind = lambda do |active, device|
        if active.size == graphs.size
          yield new(active, rows, model, candidates, sampling, batch, device, capacity, track: !!lifetime)
        else
          graph = graphs.fetch(active.size)
          previous = [active.last[1], active.last[0].output] unless active.empty?
          graph.run(resident: true, previous: previous, gpu_index: gpu_index, readback: graph == graphs.last,
                    lifetime: lifetime) do |ctx, arena, name|
            bind.call(active + [[graph, ctx, arena]], name)
          end
        end
      end
      bind.call([], nil)
    ensure
      rows&.close unless lifetime
    end

    def initialize(active, rows, model, candidates, sampling, batch, device, capacity, track: false)
      @active, @rows, @candidates, @batch, @device = active, rows, candidates, batch, device
      @width = model.metadata.fetch('muse-glimmer.embedding_length')
      @capacity = capacity
      @chain = active.map { |_, ctx, _| ctx }
      @taps = active.filter_map { |g, ctx, _| [ctx, g.tap] if g.tap }
      raise 'expected five feature taps or none' unless @taps.empty? || @taps.size == 5
      @history = [] if sampling&.penalties?
      @tokens = [] if track
      @position = 0
      @profile_prompt = ENV['CITRI_PROFILE_PROMPT'] == '1'
      @host_timing = ENV['CITRI_HOST_TIMING'] == '1'
      @profile_sums = Hash.new(0.0)
      @profile_batches = 0
      @host_prep_ms = @host_run_ms = 0.0
      @host_batches = 0
    end

    def set_tail_resident(on_device)
      return if @tail_on_device == on_device
      @tail_on_device = on_device
      @active.each { |_, ctx, _| Compute.check(Compute.tail_resident(ctx, on_device)) }
    end

    def state_bytes = @active[0...-1].sum { |g, _, _| g.zero.sum { |_, words| words*4 } }
    def kv_bytes(tokens) = @active.sum { |g, _, _| g.kv_bytes(tokens) }

    def transfer_kv(tokens, kv, stored_tokens = nil)
      pos = 0
      @active.each { |g, ctx, _| pos = g.transfer_kv(ctx, tokens, kv, stored_tokens, pos) }
    end

    # The sliding-window rings (and the groups' other state) at the current
    # position, as [states, nil] for the prompt cache. begin_snapshot runs
    # the device-to-staging copy now and returns a callable that copies
    # staging into Ruby strings, so the prompt cache can defer that host
    # copy to a thread overlapping the next segment's GPU work.
    def begin_snapshot
      t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC) if @host_timing
      Compute.check(Compute.run_chain(@chain, @active.size-1, Compute::SAVE_STATE))
      t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC) if @host_timing
      active = @active
      host_timing = @host_timing
      lambda do
        result = [active[0...-1].flat_map { |g, _, arena| Compute.read_state(arena, g.zero) }, nil]
        if host_timing
          warn format('citri snapshot target: gpu-copy %.1f ms, read_state %.1f ms, %.1f MB',
                      (t1-t0)*1000, (Process.clock_gettime(Process::CLOCK_MONOTONIC)-t1)*1000,
                      result.first.sum(&:bytesize)/1e6)
        end
        result
      end
    end

    def snapshot = begin_snapshot.call

    # Back to `position`, whose snapshot holds the rings there (nil resets
    # them at position 0). Full-attention K/V past the position stay hidden
    # by the causal bound until new tokens overwrite them.
    def rewind(position, snapshot)
      raise ArgumentError, "missing checkpoint at #{position}" if position.positive? && !snapshot
      states, = snapshot
      reader = states&.each
      @active[0...-1].each do |g, _, arena|
        Compute.write_state(arena, g.zero, reader && Array.new(g.zero.size) { reader.next })
      end
      Compute.check(Compute.run_chain(@chain, @active.size-1, Compute::LOAD_STATE))
      @tokens.slice!(position..)
      @position = position
      @history = plain(@tokens.last(Sampling::HISTORY)) if @history
      @pending = nil
    end

    def penalty_history=(ids)
      @history = ids.last(Sampling::HISTORY) if @history
    end

    # Prompt batches of the full width, the last one padded by repeating
    # its last position, which writes no K/V. With tails: true, a remainder
    # shorter than TAIL_BATCH runs as verification-width rows (8 at a time,
    # then the rest) instead of a padded batch. Yields each run's position
    # and token count before the next run replaces its features.
    TAIL_BATCH = 64
    def prefill(ids, tails: false)
      set_tail_resident(true)
      raise RangeError, 'prompt exceeds context' if @position+ids.size > @capacity
      offset = 0
      while offset < ids.size
        rest = ids.size-offset
        batched = !tails || rest >= TAIL_BATCH
        n = [rest, batched ? @batch : 8].min
        slice = ids.slice(offset, n)
        if batched
          forward(slice, 1, false, pad: @batch)
        else
          forward(slice, n == 1 ? 0 : MuseVerifierGraph::WIDTH_MODES.fetch(n), false)
        end
        @tokens&.concat(slice)
        @history = (@history + plain(slice)).last(Sampling::HISTORY) if @history
        yield @position-n, n if block_given?
        offset += n
      end
      if @profile_prompt && @profile_batches.positive?
        total = @profile_sums.values.sum
        warn format('citri profile-prompt: %d batches, gpu %.1f ms/batch', @profile_batches, total/@profile_batches)
        @profile_sums.sort_by { |_,ms| -ms }.each do |label,ms|
          warn format('citri profile-prompt:   %-28s %8.2f ms/batch %5.1f%%', label, ms/@profile_batches, 100*ms/total)
        end
      end
      if @host_timing && @host_batches.positive?
        warn format('citri host-timing: %d batches, prep %.2f ms/batch, run+wait %.2f ms/batch',
                    @host_batches, @host_prep_ms/@host_batches, @host_run_ms/@host_batches)
      end
    end

    # The five tap groups' contexts and the word offsets of their feature
    # rows (row i of the last run at offset+i*width), in tap order.
    def tap_sources = @taps

    def verification_times(width)
      sums = Hash.new(0.0)
      @active.each { |g, ctx, _| g.verification_times(ctx, width).each { |name, ms| sums[name] += ms } }
      sums
    end

    def step(id)
      set_tail_resident(false)
      row = forward([id], 0, true).first
      @tokens&.push(id)
      row
    end

    # Rows describe the distribution after each input (anchor first).
    def verify(ids)
      set_tail_resident(false)
      raise ArgumentError, 'verification widths are 1 to 8' unless ids.size.between?(1, 8)
      @pending = [@position, ids.dup]
      rows = forward(ids, ids.size == 1 ? 0 : MuseVerifierGraph::WIDTH_MODES.fetch(ids.size), true)
      @position = @pending.first
      rows
    end

    def commit(count)
      position, ids = @pending
      raise RangeError, 'invalid accepted prefix' unless count.between?(1, ids.size)
      @position = position + count
      @history = (@history + ids.first(count)).last(Sampling::HISTORY) if @history
      @tokens&.concat(ids.first(count))
      @pending = nil
    end

    private

    def plain(ids) = ids.map { |id| id.negative? ? @image_token : id }

    def forward(ids, mode, head, pad: ids.size)
      host_t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC) if @host_timing && mode == 1
      graph, _, arena = @active.first
      images = ids if ids.any?(&:negative?)
      ids = plain(ids) if images
      @rows.gather(ids) { |bytes| arena.pointer(graph.input*4, bytes) }
      images&.each_with_index do |id, i|
        next unless id.negative?
        raise ArgumentError, 'image tokens need an image encoder' unless @images
        image, = @images.fetch(id)
        raise 'Muse Glimmer images take one position per token' unless image.n_pos == image.count
        arena[(graph.input+i*@width)*4, @width*4] = @images.row(id)
      end
      positions = ((@position...@position+ids.size).to_a + [@position+ids.size-1]*(pad-ids.size)).pack('L<*')
      if pad > ids.size
        padding = (pad-ids.size)*@width*4
        arena[(graph.input+ids.size*@width)*4, padding] = "\0" * padding
      end
      @active.each do |g, _, a|
        next if !head && g == @active.last.first
        a[g.position*4, positions.bytesize] = positions
      end
      if head && @history
        g, _, a = @active.last
        history = g.write_penalty_history(a, @history, ids)
        @history = history unless @pending
      end
      if host_t0
        host_t1 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        @host_prep_ms += (host_t1-host_t0)*1000
      end
      Compute.check(Compute.run_chain(@chain, head ? @active.size : @active.size-1, mode))
      if host_t0
        @host_run_ms += (Process.clock_gettime(Process::CLOCK_MONOTONIC)-host_t1)*1000
        @host_batches += 1
      end
      if @profile_prompt && mode == 1
        @active[0...-1].each { |g, ctx, _| g.prompt_times(ctx).each { |k,ms| @profile_sums[k] += ms } }
        @profile_batches += 1
      end
      @position += ids.size
      return unless head
      g, _, a = @active.last
      bytes = @candidates*8
      ids.size.times.map { |i| a[g.output*4+i*bytes, bytes] }
    end
  end
end
