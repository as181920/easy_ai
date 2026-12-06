#!/usr/bin/env ruby
require "optparse"
require_relative "model_structure/diagram"
require_relative "model_structure/forward"

root = File.expand_path("../..", __dir__)
flow = false
parser = OptionParser.new do |opts|
  opts.banner = "Usage: ruby #{$PROGRAM_NAME} [--flow] easy_ai|qwen3 OUTPUT [CHECKPOINT|GGUF]"
  opts.on("--flow", "Draw inference data flow as SVG or PNG (default: layer tree as SVG)") { flow = true }
end
parser.parse!
kind, output, source = ARGV
abort parser.to_s unless (2..3).cover?(ARGV.size) && %w[easy_ai qwen3].include?(kind)
abort "Use an .svg filename for the layer tree" unless flow || File.extname(output) == ".svg"
if kind == "easy_ai"
  require_relative "../../lib/easy_ai"
  model = source ? EasyAI::Decision::Checkpoint.load(source).fetch(:model) : EasyAI::Decision::ChoiceModel.new
  graph = flow ? ModelStructure::Forward.easy_ai(model.config) : ModelStructure.easy_ai(model)
else
  source ||= File.join(root, "data/distillation/downloads/Qwen3-4B-Q4_K_M.gguf")
  abort "Missing GGUF: #{source}. See the chapter README for the pinned download." unless File.file?(source)
  header = File.open(source, "rb") { |io| ModelStructure::Gguf.new(io) }
  graph = flow ? ModelStructure::Forward.qwen3(header) : ModelStructure.qwen3(header)
end
flow ? graph.save(output) : graph.save_svg(output)
puts "Wrote #{output}"
