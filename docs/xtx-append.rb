# Append probe against a running engine server on 127.0.0.1:8091: after a long
# prompt and its reply, append a 200-char and then a 1-KB message, and after
# each replace that last message with another of the same size (a retry).
# Usage: ruby xtx-append.rb TEXT_FILE
require 'json'
require 'net/http'

TEXT = File.read(ARGV.fetch(0))

def ask(label, messages, key)
  body = {messages: messages, temperature: 0, max_tokens: 256, prompt_cache_key: key, reasoning_effort: 'low'}
  started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  res = Net::HTTP.start('127.0.0.1', 8091, read_timeout: 600) { |h| h.post('/v1/chat/completions', JSON.generate(body), 'content-type' => 'application/json') }
  wall = Process.clock_gettime(Process::CLOCK_MONOTONIC) - started
  abort res.body unless res.code == '200'
  out = JSON.parse(res.body)
  t = out['timings']
  puts format('%-14s wall %.2f s  cached %d  fresh %d  prefill %.0f ms  out %d', label, wall, t['cache_n'], t['prompt_n'], t['prompt_ms'], t['predicted_n'])
  out.dig('choices', 0, 'message').slice('role', 'content', 'reasoning_content')
end

# About 8K and 40K tokens of the text.
{'8K' => 28_000, '40K' => 140_000}.each do |name, chars|
  messages = [{'role' => 'user', 'content' => "#{TEXT[0, chars]}\nSummarize the text above in one sentence."}]
  messages << ask("#{name} base", messages, name)
  [200, 1024].each do |size|
    message = ->(from) { {'role' => 'user', 'content' => "Now answer briefly about this excerpt: #{TEXT[from, size]}"[0, size]} }
    ask("#{name} +#{size}ch", messages + [message.(chars)], name)
    messages << message.(chars + 2000)
    messages << ask("#{name} retry #{size}ch", messages, name)
  end
end
