require_relative 'base'
require_relative 'core'
require_relative 'muse_generation'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # The prompt cache for Muse Glimmer: the target (MuseVerifier) and, with a
  # drafter, DFlash2 decoding. Sessions, parking and checkpoints are the
  # core's; a checkpoint holds the sliding-window rings of the target and the
  # drafter's K/V rings.
  class MusePromptCache < Citri::PromptCache
    WIDTH = 8
    CONFIDENCE = 0.35

    def initialize(model, vocab, capacity, draft: nil, gpu_index: nil, images: nil, image_token: nil, **options)
      super(capacity, **options)
      @model, @vocab, @gpu_index, @images, @image_token = model, vocab, gpu_index, images, image_token
      @draft_model = GGUF.new(draft) if draft
    end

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
      MuseVerifier.open(@model, @capacity, taps: taps, batch: MuseGlimmer::RING_SLACK, candidates: candidates,
                        sampling: sampling, gpu_index: @gpu_index, lifetime: @lifetime) do |target|
        @target = target
        target.set_images(@images, @image_token) if @images
        MuseDraft.open(@draft_model, @model, @capacity, target, lifetime: @lifetime) { |d| @drafter = d } if @draft_model
      end
      @configuration = key
    end

    # The drafter needs the features of the last positions of its window.
    # Segments whose checkpoint will be thinned away (checkpoint: false)
    # skip injection entirely; see PromptCache#generate.
    def prefill_segment(ids, pos, stop, timings, checkpoint: true)
      window = @draft_model&.metadata&.fetch('dflash.attention.sliding_window')
      # Everything before this suffix falls out of the drafter's sliding window.
      @drafter.rewind(nil) if @drafter && checkpoint && stop-pos > window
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
        next unless @drafter && checkpoint
        from = [tail, first].max
        @drafter.inject(from, from-first, first+n-from) if first+n > from
      end
      if ENV['CITRI_HOST_TIMING'] == '1' && @drafter
        s = @drafter.seconds
        warn format('citri inject: segment %d..%d checkpoint=%s, total inject %.1f ms in %d runs',
                    pos, stop, checkpoint, (s[:inject] || 0)*1000, s[:injections] || 0)
      end
    end

    def decode(ids, boundary, limit, sampling, seed, timings, &emit)
      rng = Random.new(seed)
      token = sampling.sample(@target.step(ids.last), rng)
      @drafter&.inject(boundary, 0, 1, defer: true)
      timings&.finish_prompt
      if @drafter
        # Drop the prefill tail first: the drafter arena starts in host
        # memory on a 20GB card, and reupload can only move it into VRAM
        # once the tail's device memory is freed.
        @target.set_tail_resident(false)
        @drafter.reupload
        rounds, emitted, proposed, accepted, elapsed = MuseDFlash.decode(@target, @drafter, @vocab, token, limit, @capacity, WIDTH, sampling, rng,
                          Random.new(seed ^ 0x85ebca6b), CONFIDENCE, &emit)
        if rounds.positive?
          warn format('citri decode-stats: %d rounds, %d emitted, %.2f tok/round, %d/%d accepted, draft %.2f ms/round, verify %.2f ms/round, features %.2f ms/round',
                      rounds, emitted, emitted.to_f/rounds, accepted, proposed,
                      elapsed[:draft]*1000/rounds, elapsed[:verify_run]*1000/rounds, elapsed[:features]*1000/rounds)
        end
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
