require_relative 'base'
require_relative 'core'
require_relative 'muse_generation'
require_relative 'shared_region'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # The prompt cache for Muse Glimmer: the target (MuseVerifier) and, with a
  # drafter, DFlash2 decoding. Sessions, parking and checkpoints are the
  # core's; a checkpoint holds the sliding-window rings of the target and the
  # drafter's K/V rings.
  class MusePromptCache < Citri::PromptCache
    WIDTH = 8
    CONFIDENCE = 0.35

    # share_drafter: the drafter's arena and the target's prefill workspaces
    # share device memory (SharedRegion); the drafter's features then wait
    # in a ring until decoding.
    def initialize(model, vocab, capacity, draft: nil, gpu_index: nil, images: nil, image_token: nil, share_drafter: false,
                   **options)
      super(capacity, **options)
      @model, @vocab, @gpu_index, @images, @image_token = model, vocab, gpu_index, images, image_token
      @draft_model = GGUF.new(draft) if draft
      @share_drafter = share_drafter && !!draft
    end

    # The bytes the shared region saves (nil without one).
    def shared_bytes = @region&.saved_bytes

    # Allocates the device state of requests with these sampling settings,
    # so that a context the card cannot hold fails before the first request.
    def allocate(sampling) = bind(prepare_sampling(sampling, []), 0)

    private

    def prepare_sampling(sampling, ids) = sampling.for_generation(@vocab, ids)
    def begin_prompt = @drafter&.flush_injection

    def release_device
      @lifetime&.close
      @lifetime = nil
    end

    def bind(sampling, _prompt_tokens)
      candidates = sampling.greedy_throughout? ? 1 : sampling.top_k
      key = [candidates, sampling.presence_penalty, sampling.repetition_penalty]
      return if key == @configuration
      park(@session_limit) if @target
      release_graph
      @lifetime = Compute::Lifetime.new
      taps = @draft_model ? @draft_model.metadata.fetch('dflash.target_layers') : []
      batch = MuseGlimmer::RING_SLACK
      graphs = drafter_graph = @region = nil
      if @share_drafter
        graphs = MuseVerifierGraph.groups(@model, @capacity, taps: taps, batch: batch, candidates: candidates, sampling: sampling,
                                          split_temporaries: true)
        drafter_graph = MuseDrafter.new(@draft_model, @model, @capacity, sources: graphs.filter_map(&:tap))
        @region = SharedRegion.new(graphs, drafter_graph)
      end
      MuseVerifier.open(@model, @capacity, taps: taps, batch: batch, candidates: candidates, sampling: sampling,
                        gpu_index: @gpu_index, lifetime: @lifetime, graphs: graphs, region: @region,
                        ring: (window if @region)) do |target|
        @target = target
        target.set_images(@images, @image_token) if @images
        if @draft_model
          MuseDraft.open(@draft_model, @model, @capacity, target, lifetime: @lifetime, graph: drafter_graph, region: @region) do |d|
            @drafter = @region ? ResidentDrafter.new(d) : d
          end
        end
      end
      @configuration = key
    end

    def window = @draft_model&.metadata&.fetch('dflash.attention.sliding_window')

    # The drafter needs the features of the last positions of its window.
    def prefill_segment(ids, pos, stop, timings)
      return prefill_shared(ids, pos, stop, timings) if @region
      window = self.window
      # Everything before this suffix falls out of the drafter's sliding window.
      @drafter.rewind(nil) if @drafter && stop-pos > window
      tail = stop-(window || 0)
      @target.prefill(ids.slice(pos, stop-pos), tails: true) do |first, n|
        begin
          timings&.advance_prompt(n)
        rescue Cancelled
          # The drafter may have skipped the prefix of this segment.
          if @drafter
            @target.rewind(0, nil)
            @drafter.rewind(nil)
            self.checkpoints = {}
          end
          raise
        end
        next unless @drafter
        from = [tail, first].max
        @drafter.inject(from, from-first, first+n-from) if first+n > from
      end
    end

    # With a shared region the drafter is out: the segment's rows that its
    # window will need go to the feature ring, for decode to inject.
    def prefill_shared(ids, pos, stop, timings)
      window = self.window
      @drafter.evict
      @target.restore_prefill_images
      unless @drafter.deferred&.last == pos
        @drafter.forget_rings if @drafter.deferred
        @drafter.deferred = [pos, pos]
      end
      tail = stop-window
      @target.prefill(ids.slice(pos, stop-pos), tails: true) do |first, n|
        begin
          timings&.advance_prompt(n)
        rescue Cancelled
          @target.rewind(0, nil)
          @drafter.rewind(nil)
          self.checkpoints = {}
          raise
        end
        from = [tail, first].max
        @target.ring_store(from, from-first, first+n-from) if first+n > from
      end
      from = @drafter.deferred.first
      if stop-from > window
        @drafter.forget_rings
        from = stop-window
      end
      @drafter.deferred = [from, stop]
    end

    # The drafter back in the region, with the features the prompt left.
    def restore_drafter(boundary)
      @drafter.restore
      from, to = @drafter.deferred
      @drafter.deferred = nil
      return unless from
      raise "deferred features end at #{to}, not #{boundary}" unless to == boundary
      (from...to).step(@target.batch) do |position|
        n = [to-position, @target.batch].min
        @target.ring_load(position, n)
        @drafter.inject(position, 0, n)
      end
    end

    def decode(ids, boundary, limit, sampling, seed, timings, &emit)
      restore_drafter(boundary) if @region
      rng = Random.new(seed)
      token = sampling.sample(@target.step(ids.last), rng)
      @drafter&.inject(boundary, 0, 1, defer: true)
      timings&.finish_prompt
      if @drafter
        MuseDFlash.decode(@target, @drafter, @vocab, token, limit, @capacity, WIDTH, sampling, rng,
                          Random.new(seed ^ 0x85ebca6b), CONFIDENCE, &emit)
      else
        limit.times do |i|
          break if Vocab.eog?(@vocab, token)
          yield token
          sampling = sampling.after_token(token)
          token = sampling.sample(@target.step(token), rng) if i+1 < limit
        end
      end
    end
  end
end
