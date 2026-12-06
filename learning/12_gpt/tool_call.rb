require "faraday"
require "json"
require "yaml"

# A complete tool-calling conversation with a local llama-server.
class CourseToolChat
  COURSE_DIR = File.expand_path("..", __dir__)
  TOOL = {
    type: "function",
    function: {
      name: "search_course",
      description: "Search English chapter titles using one topic keyword, e.g. LoRA. Returns matching titles and README paths.",
      parameters: {
        type: "object", properties: { query: { type: "string", description: "One literal keyword in an English chapter title." } },
        required: ["query"], additionalProperties: false
      }
    }
  }.freeze

  def initialize(connection:, model:, course_dir: COURSE_DIR)
    @connection = connection
    @model = model
    @course_dir = course_dir
  end

  def ask(question)
    messages = [
      { role: "system", content: "For questions about this course, use search_course. Cite the returned README path. Report missing matches honestly." },
      { role: "user", content: question }
    ]
    tool_rounds = 0
    loop do
      choice = complete(messages)
      message = choice.fetch("message")
      case choice.fetch("finish_reason")
      when "stop"
        answer = message["content"]
        raise "Expected a final text answer" unless answer.is_a?(String) && !answer.strip.empty?
        return answer
      when "tool_calls"
        raise "Tool-call limit reached" if tool_rounds >= 3
        calls = message.fetch("tool_calls")
        raise "Expected at least one tool call" unless calls.is_a?(Array) && !calls.empty?
        ids = calls.map { |call| call.fetch("id", nil) }
        unless ids.all? { |id| id.is_a?(String) && !id.strip.empty? } && ids.uniq.size == ids.size
          raise "Expected a unique, non-empty ID for each tool call in the turn"
        end
        messages << message
        calls.each do |call|
          id = call.fetch("id")
          result = execute(call.fetch("function"))
          yield(call, result) if block_given?
          messages << { role: "tool", tool_call_id: id, content: JSON.generate(result) }
        end
        tool_rounds += 1
      else
        raise "Incomplete chat response (#{choice['finish_reason']})"
      end
    end
  end

  private

    def complete(messages)
      response = @connection.post("chat/completions") do |request|
        request.headers["Content-Type"] = "application/json"
        request.body = JSON.generate(model: @model, messages: messages, tools: [TOOL],
          temperature: 0, max_tokens: 256, chat_template_kwargs: { enable_thinking: false })
      end
      raise "llama-server returned HTTP #{response.status}: #{response.body.to_s[0, 300]}" unless response.success?
      JSON.parse(response.body).fetch("choices").fetch(0)
    end

    def execute(function)
      return { error: "Unknown tool: #{function['name']}" } unless function["name"] == "search_course"
      arguments = JSON.parse(function.fetch("arguments"))
      unless arguments.is_a?(Hash) && arguments.keys == ["query"] && arguments["query"].is_a?(String) && !arguments["query"].strip.empty?
        return { error: "search_course expects one non-empty string argument named query" }
      end
      query = arguments.fetch("query").strip.downcase
      matches = Dir.glob("[0-9][0-9]_*/README.md", base: @course_dir).filter_map do |path|
        title = File.open(File.join(@course_dir, path), &:gets).to_s.delete_prefix("# ").strip
        { title: title, path: "learning/#{path}" } if title.downcase.include?(query)
      end
      { matches: matches }
    rescue JSON::ParserError, KeyError, TypeError
      { error: "Expected JSON arguments with a query string" }
    end
end

if $PROGRAM_NAME == __FILE__
  config = YAML.safe_load_file(File.expand_path("../../config/distillation/qwen3_4b.yml", __dir__))
  connection = Faraday.new(url: config.fetch("endpoint"), proxy: nil) do |client|
    client.options.open_timeout = 5
    client.options.timeout = 120
  end
  question = ARGV.empty? ? "Which chapter teaches LoRA? Give its README path." : ARGV.join(" ")
  chat = CourseToolChat.new(connection: connection, model: config.fetch("model"))
  begin
    answer = chat.ask(question) do |call, result|
      puts "→ #{call.dig('function', 'name')} #{call.dig('function', 'arguments')}"
      puts "← #{JSON.generate(result)}"
    end
    puts answer
  rescue Faraday::ConnectionFailed, Faraday::TimeoutError => error
    abort "Local llama-server at #{config.fetch('endpoint')}: #{error.message}"
  end
end
