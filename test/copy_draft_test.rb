require 'minitest/autorun'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/copy_draft'

class CopyDraftTest < Minitest::Test
  Copy = Citri::Engine::MuseGlimmer15::RX7900XTX::CopyDraft

  def test_proposes_what_followed_the_last_occurrence
    text = (1..Copy::KEY+5).to_a
    copy = Copy.new(text + [99])
    assert_empty copy.propose(7)
    (1..Copy::KEY).each { |id| copy.push(id) }
    assert_equal (Copy::KEY+1..Copy::KEY+5).to_a + [99, 1], copy.propose(7).map(&:first)
    assert_equal({ Copy::KEY+1 => 1.0 }, copy.propose(1).first.last)
  end

  def test_stops_before_an_image_position
    text = (1..Copy::KEY).to_a
    copy = Copy.new(text + [50, -1, 51] + text)
    assert_equal [50], copy.propose(7).map(&:first)
  end
end
