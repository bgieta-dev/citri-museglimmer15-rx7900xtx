require 'minitest/autorun'
require 'minitest/mock'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/muse_prompt_cache'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/muse_verifier'

class MusePromptCacheTest < Minitest::Test
  Cache = Citri::Engine::MuseGlimmer15::RX7900XTX::MusePromptCache
  Settings = Struct.new(:temperature, :top_k, :presence_penalty, :repetition_penalty) do
    def greedy_throughout? = temperature.zero?
  end

  class Target
    attr_reader :tokens, :heads, :runs
    def initialize = (@tokens, @heads, @runs = [], [], [])
    def position = @tokens.size
    def state_bytes = 16
    def kv_bytes(n) = n*8
    def snapshot = [[[position].pack('Q')], nil]
    def rewind(n, _saved) = @tokens.slice!(n..)
    def replace_head(_graph, candidates, _sampling, **) = @heads << candidates

    def prefill(ids)
      ids.each_slice(512) do |batch|
        @runs << batch.size
        @tokens.concat(batch)
        yield position-batch.size, batch.size
      end
    end
  end

  class Drafter
    attr_reader :rows
    def initialize = @rows = []
    def state_bytes = 8
    def snapshot = [[@rows.size.to_s], nil]
    def rewind(saved) = (@rows.clear unless saved)
    def flush_injection; end
    def inject(position, _row, count) = @rows |= (position...position+count).to_a
  end

  class Engine < Cache
    def initialize(target, drafter)
      super(nil, nil, 1 << 20, message_start: -1)
      @fake, @fake_drafter = target, drafter
    end

    private

    def prepare_sampling(sampling, _ids) = sampling
    def window = 2048
    def bind(*) = (@target, @drafter = @fake, @fake_drafter)
  end

  class Timings
    def initialize(stop_after) = @left = stop_after
    def start_prompt(*) = nil
    def finish_prompt = nil

    def advance_prompt(_n)
      raise Citri::Cancelled if (@left -= 1).zero?
    end
  end

  def test_abort_during_prefill_keeps_the_session
    target, drafter = Target.new, Drafter.new
    cache = Engine.new(target, drafter)
    ids = (0...20_000).to_a
    assert_raises(Citri::Cancelled) do
      cache.generate(ids, 0, sampling: nil, seed: 1, reuse: true, key: 'a', timings: Timings.new(20))
    end
    reached = target.position
    assert_operator reached, :>, 8192
    cache.generate(ids, 0, sampling: nil, seed: 1, reuse: true, key: 'a', timings: Timings.new(-1))
    assert_equal reached, cache.cached_tokens
    assert_equal ids.first(ids.size-1), target.tokens
    assert_equal (ids.size-1-2048...ids.size-1).to_a, drafter.rows.last(2048)
  ensure
    cache&.close
  end

  def test_a_rewritten_reply_restores_the_previous_prompt_end
    cache = Engine.new(Target.new, Drafter.new)
    ids = (0...10_000).to_a
    run = lambda do |prompt|
      cache.generate(prompt, 0, sampling: nil, seed: 1, reuse: true, key: 'a')
      cache.cached_tokens
    end
    run.(ids.first(9000))
    run.(ids)
    assert_equal 8999, run.(ids.first(9100) + (20_000...20_500).to_a)
  ensure
    cache&.close
  end

  def test_an_edited_last_message_restores_the_checkpoint_before_it
    cache = Engine.new(Target.new, Drafter.new)
    history = (0...9000).to_a
    prompt = ->(message) { history + [-1] + message + [-1, 7] }
    run = lambda do |ids|
      cache.generate(ids, 0, sampling: nil, seed: 1, reuse: true, key: 'a')
      cache.cached_tokens
    end
    run.(prompt.((20_000...21_000).to_a))
    assert_equal 9000, run.(prompt.((50_000...50_100).to_a))
  ensure
    cache&.close
  end

  def test_an_append_after_a_reply_prefills_in_one_run_and_stays_rewindable
    target = Target.new
    cache = Engine.new(target, Drafter.new)
    run = lambda do |ids|
      cache.generate(ids, 0, sampling: nil, seed: 1, reuse: true, key: 'a')
      cache.cached_tokens
    end
    history = (0...9000).to_a + [-1, 1, -1, 7]
    run.(history)
    target.tokens.push(*(7..30))
    reply_end = target.tokens.dup
    target.runs.clear
    run.(reply_end + [8, -1] + (100..150).to_a + [-1, 7])
    assert_equal 1, target.runs.size
    assert_equal reply_end.size, run.(reply_end + [8, -1] + (200..260).to_a + [-1, 7])
  ensure
    cache&.close
  end

  def bound(settings)
    target = Target.new
    cache = Cache.new(nil, nil, 4096)
    cache.instance_variable_set(:@target, target)
    cache.instance_variable_set(:@configuration, Cache.configuration(settings))
    cache.instance_variable_set(:@head_lifetime, Citri::Engine::MuseGlimmer15::RX7900XTX::Compute::Lifetime.new)
    [cache, target]
  end

  def test_temperature_change_reuses_the_sampled_head
    cache, target = bound(Settings.new(1.0, 64, 0.0, 1.0))
    Cache.stub(:head, :graph) do
      cache.send(:bind, Settings.new(0.0, 64, 0.0, 1.0), 0)
      cache.send(:bind, Settings.new(0.7, 64, 0.0, 1.0), 0)
    end
    assert_empty target.heads
  end

  def test_other_sampling_changes_replace_only_the_head
    cache, target = bound(Settings.new(0.0, 64, 0.0, 1.0))
    Cache.stub(:head, :graph) do
      cache.send(:bind, Settings.new(1.0, 64, 0.0, 1.0), 0)
      cache.send(:bind, Settings.new(1.0, 64, 0.5, 1.0), 0)
    end
    assert_equal [64, 64], target.heads
    assert_same target, cache.instance_variable_get(:@target)
  end
end
