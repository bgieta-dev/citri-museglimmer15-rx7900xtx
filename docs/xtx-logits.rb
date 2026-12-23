# Logits of a prompt prefilled from the prompt cache against the same prompt
# prefilled afresh, byte for byte, at the decode step (top 64 candidates).
# Usage (in an engine tree): ruby -I lib xtx-logits.rb MODEL DRAFT TEXT_FILE
require 'citri/engine/museglimmer15/rx7900xtx/muse_prompt_cache'

engine = Citri::Engine::MuseGlimmer15::RX7900XTX
model = engine::GGUF.new(ARGV[0])
vocab = engine::Vocab.open(ARGV[0])
start = engine::Vocab.tokens(vocab, '<|start|>', true, false).fetch(0)
text = engine::Vocab.tokens(vocab, File.binread(ARGV[2]))

probe = Class.new(engine::MusePromptCache) do
  attr_reader :row
  define_method(:decode) { |ids, *| @row = @target.step(ids.last) }
  private :decode
end
cache = probe.new(model, vocab, 65_536, draft: ARGV[1], message_start: start, ram_mib: 8192)
sampling = engine::Sampling.new(temperature: 1.0, top_k: 64)
run = lambda do |ids, reuse|
  t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  cache.generate(ids, 1, sampling: sampling, seed: 1, reuse: reuse, key: 'a')
  [cache.row, cache.cached_tokens, (Process.clock_gettime(Process::CLOCK_MONOTONIC) - t) * 1000]
end

failed = false
[8000, 40_000].each do |size|
  head = text[0, size] + [start]
  long = head + text[size, 1200] + [start, text[0]]
  [1, 6, 30, 53, 280, 700].each do |n|
    edit = head + text[size + 2000, n] + [start, text[0]]
    cache.instance_variable_set(:@message_start, nil)
    fresh, = run.(edit, false)
    cache.instance_variable_set(:@message_start, start)
    run.(long, false)
    cached, reused, ms = run.(edit, true)
    same = fresh == cached
    failed ||= !same
    puts format('%5d +%-4d cached %6d  fresh %5d  %6.0f ms  %s', size, n, reused, edit.size - reused, ms, same ? 'identical' : 'DIFF')
  end
end
cache.close
exit(failed ? 1 : 0)
