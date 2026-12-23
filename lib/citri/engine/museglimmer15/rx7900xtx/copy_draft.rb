require_relative 'base'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # Proposals copied from the context: when the last KEY tokens occurred
  # before, the tokens that followed them then. An edit or rewrite of text in
  # the context then needs no drafter run. As deterministic proposals they go
  # through the same rejection sampling as the drafter's, with all of q on the
  # proposed token, so a wrong copy (or a hash collision) is only rejected.
  class CopyDraft
    # 16 gained 44-65% on two of three rewrites (10% on the third) and changed
    # nothing on prose; 2 to 6 proposed copies worse than the drafter's.
    KEY = 16

    def initialize(tokens)
      @tokens = []
      @window = []
      @follows = {}
      tokens.each { |id| push(id) }
    end

    def push(id)
      @tokens << id
      @window.shift if @window.size == KEY
      @window << id
      # Where the tokens after these KEY will be: none yet for the newest.
      @previous, @follows[@window.hash] = @follows[@window.hash], @tokens.size if @window.size == KEY
    end

    # At most count proposals to follow the tokens so far, or [].
    def propose(count)
      at = @previous
      return [] unless at
      # Negative ids are image positions, which only the prompt can hold.
      @tokens[at, count].take_while { |id| !id.negative? }.map { |id| [id, { id => 1.0 }] }
    end
  end
end
