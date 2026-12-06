require_relative "../test_helper"
require_relative "../../12_gpt/tool_call"
require "fileutils"
require "tmpdir"

class ToolCallTest < Minitest::Test
  def setup
    @requests = []
    @course_dir = Dir.mktmpdir
    Dir.mkdir(File.join(@course_dir, "42_fixture"))
    File.write(File.join(@course_dir, "42_fixture/README.md"), "# 42 · Testing LoRA\nA body-only keyword: penguin")
  end

  def teardown
    FileUtils.remove_entry(@course_dir)
  end

  def test_round_trip_preserves_message_history_and_call_ids
    calls = [tool_call("a", '{"query":"lOrA"}'), tool_call("b", '{"query":"penguin"}')]
    chat = scripted(tool_turn(calls), final_turn)
    answer = chat.ask("Which chapter?")
    first, second = @requests
    tools = first.fetch("tools")

    assert_equal ["search_course"], tools.map { |tool| tool.dig("function", "name") }
    assert_equal ["system", "user", "assistant", "tool", "tool"], second.fetch("messages").map { |message| message.fetch("role") }
    assert_equal calls, second.dig("messages", 2, "tool_calls")
    assert_equal ["a", "b"], second.fetch("messages").last(2).map { |message| message.fetch("tool_call_id") }
    assert_equal "Finished.", answer
  end

  def test_search_matches_titles_case_insensitively_and_returns_relative_paths
    calls = [tool_call("a", '{"query":"  lOrA "}'), tool_call("b", '{"query":"penguin"}')]
    scripted(tool_turn(calls), final_turn).ask("Search the titles")

    assert_equal [{ "title" => "42 · Testing LoRA", "path" => "learning/42_fixture/README.md" }], result(3).fetch("matches")
    assert_empty result(4).fetch("matches")
  end

  def test_bad_calls_return_errors_with_ids_and_allow_a_corrected_call
    calls = [tool_call("a", "{}", "unknown_tool"), tool_call("b", "{"), tool_call("c", '{"query":4}')]
    chat = scripted(tool_turn(calls), tool_turn([tool_call("d", '{"query":"LoRA"}')]), final_turn)
    answer = chat.ask("Find LoRA")
    messages = @requests.last.fetch("messages").select { |message| message["role"] == "tool" }

    assert_equal ["a", "b", "c", "d"], messages.map { |message| message.fetch("tool_call_id") }
    assert messages.first(3).all? { |message| JSON.parse(message.fetch("content")).key?("error") }
    assert_equal 1, JSON.parse(messages.last.fetch("content")).fetch("matches").size
    assert_equal "Finished.", answer
  end

  def test_plain_text_returns_without_executing_a_tool
    chat = scripted(final_turn)

    assert_equal "Finished.", chat.ask("Hello") { flunk "Unexpected tool execution" }
    assert_equal 1, @requests.size
  end

  def test_invalid_or_duplicate_ids_reject_the_turn_before_any_tool_runs
    [nil, " ", "a"].each do |invalid_id|
      calls = [tool_call("a", '{"query":"LoRA"}'), tool_call(invalid_id, '{"query":"GPT"}')]
      error = assert_raises(RuntimeError) do
        scripted(tool_turn(calls)).ask("Search both") { flunk "Tool ran with ambiguous result routing" }
      end

      assert_match(/ID/, error.message)
    end
  end

  def test_stops_after_three_tool_rounds
    turn = tool_turn([tool_call("a", '{"query":"LoRA"}')])
    chat = scripted(turn, turn, turn, turn)
    results = []

    error = assert_raises(RuntimeError) { chat.ask("Again") { |_call, result| results << result } }

    assert_match(/limit/, error.message)
    assert_equal 3, results.size
  end

  def test_truncated_or_empty_responses_are_not_accepted_as_final_answers
    [[final_turn.merge("finish_reason" => "length"), /length/], [final_turn(" "), /final text/], [tool_turn([]), /at least one/]].each do |turn, expected|
      error = assert_raises(RuntimeError) { scripted(turn).ask("Hi") }

      assert_match expected, error.message
    end
  end

  private

    def scripted(*choices)
      stubs = Faraday::Adapter::Test::Stubs.new do |stub|
        stub.post("/v1/chat/completions") do |env|
          @requests << JSON.parse(env.body)
          choice = choices.shift || flunk("Unexpected completion request")
          [200, {}, JSON.generate(choices: [choice])]
        end
      end
      connection = Faraday.new(url: "http://localhost/v1") { |client| client.adapter :test, stubs }
      CourseToolChat.new(connection: connection, model: "fixture", course_dir: @course_dir)
    end

    def result(index)
      JSON.parse(@requests.last.fetch("messages").fetch(index).fetch("content"))
    end

    def tool_call(id, arguments, name = "search_course")
      { "id" => id, "type" => "function", "function" => { "name" => name, "arguments" => arguments } }
    end

    def tool_turn(calls)
      { "finish_reason" => "tool_calls", "message" => { "role" => "assistant", "content" => nil, "tool_calls" => calls } }
    end

    def final_turn(content = "Finished.")
      { "finish_reason" => "stop", "message" => { "role" => "assistant", "content" => content } }
    end
end
