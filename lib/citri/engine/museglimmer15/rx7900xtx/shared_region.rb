require 'delegate'
require_relative 'base'
require_relative 'compute'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # Device memory that the verifier groups' prefill workspaces and the
  # drafter's arena use in turn, when the card cannot hold both: each
  # group's prefill span (MuseVerifierGraph#prefill_span) sits at its own
  # offset, and the drafter's whole arena over all of them. The verifier
  # restores its spans' parameters before it prefills, and the drafter its
  # arena (from a host image) before it decodes; ResidentDrafter keeps track.
  class SharedRegion
    # The bytes that sharing saves, known once the first arena is placed.
    attr_reader :saved_bytes

    def initialize(verifiers, drafter)
      @verifiers, @drafter = verifiers, drafter
      verifiers.each(&:check_prefill_span)
    end

    # Before graph's upload: binds its part of the arena to the region.
    def place(graph, ctx, lifetime)
      raise ArgumentError, 'a shared region needs a lifetime' unless lifetime
      layout(ctx, lifetime) unless @region
      offset, start, length = @placements[graph]
      return unless length
      Compute.check(Compute.place_in_region(ctx, @region, offset, start, length))
    end

    # After graph's upload: the host image of what the other users overwrite.
    def keep(graph, ctx)
      ranges = if graph.equal?(@drafter)
                 [[0, (graph.temporaries_base || graph.arena_bytes/4)*4]]
               else
                 graph.prefill_image_ranges
               end
      Compute.check(Compute.keep_image(ctx, ranges.flatten.pack('Q*'))) if @placements[graph]
    end

    private

    def layout(ctx, lifetime)
      page = Compute.region_alignment(ctx)
      raise 'the GPU cannot bind memory sparsely' if page.zero?
      @placements = {}
      at = 0
      @verifiers.each do |g|
        first, last = g.prefill_span.map { |word| word*4 }
        start, stop = (first+page-1)/page*page, last/page*page
        next if stop <= start
        g.shared_span = g.prefill_span
        @placements[g] = [at, start, stop-start]
        at += stop-start
      end
      @placements[@drafter] = [0, 0, @drafter.arena_bytes]
      @saved_bytes = at
      region = @region = Compute.create_region(ctx, [at, (@drafter.arena_bytes+page-1)/page*page].max)
      lifetime.defer { Compute.free_region(region) }
    end
  end

  # The drafter of a shared region, for the prompt cache: out of the region
  # while the target prefills (its K/V rings saved), back before decoding.
  # deferred holds the positions first...last whose features wait in the
  # target's feature ring. A snapshot taken while they wait resets the
  # drafter on restore (the core documents this for intermediate segments).
  class ResidentDrafter < SimpleDelegator
    RESET = [[].freeze, :reset].freeze
    attr_accessor :deferred

    def initialize(draft)
      super
      @resident = true
      @saved = nil
      @deferred = nil
    end

    def resident? = @resident

    def snapshot
      return __getobj__.snapshot if @resident
      return RESET if !@saved || (@deferred && @deferred.first < @deferred.last)
      @saved
    end

    def rewind(snapshot)
      snapshot = nil if snapshot&.last == :reset
      @deferred = nil
      @resident ? __getobj__.rewind(snapshot) : @saved = snapshot
    end

    def flush_injection
      __getobj__.flush_injection if @resident
    end

    # The rings at the deferred range's start no longer reach it.
    def forget_rings
      @saved = nil
    end

    def evict
      return unless @resident
      __getobj__.flush_injection
      @saved = __getobj__.snapshot
      @resident = false
    end

    def restore
      return if @resident
      __getobj__.restore_image
      __getobj__.rewind(@saved)
      @saved = nil
      @resident = true
    end
  end
end
