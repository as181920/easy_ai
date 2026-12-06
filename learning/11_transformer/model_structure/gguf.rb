# Little-endian GGUF v3. Read the directory; leave tensor payloads on disk.
module ModelStructure
  class Gguf
    attr_reader :metadata, :tensors

    WIDTHS = { 0 => 1, 1 => 1, 2 => 2, 3 => 2, 4 => 4, 5 => 4, 6 => 4, 7 => 1, 10 => 8, 11 => 8, 12 => 8 }.freeze
    FIELDS = %w[general.architecture general.name general.file_type qwen3.block_count
      qwen3.embedding_length qwen3.attention.head_count qwen3.attention.head_count_kv].freeze

    def initialize(io)
      @io = io
      @size = io.size
      raise ArgumentError, "Expected little-endian GGUF v3" unless read(4) == "GGUF" && uint32 == 3
      tensor_count, field_count = read(16).unpack("Q<2")
      @metadata = {}
      field_count.times { read_field }
      @tensors = {}
      tensor_count.times { read_descriptor }
    end

    def qwen3_tensor_groups
      raise ArgumentError, "Expected Qwen3 GGUF" unless metadata.fetch("general.architecture") == "qwen3"
      count = metadata.fetch("qwen3.block_count")
      groups = tensors.group_by { |name, _| name[/\Ablk\.(\d+)\./, 1]&.to_i }
      global = groups.delete(nil) || []
      raise ArgumentError, "Block count disagrees with tensor directory" unless count.positive? && groups.size == count && groups.keys.minmax == [0, count - 1]
      [global, groups]
    end

    private

      def read(size)
        raise EOFError, "Truncated GGUF header" if size > @size - @io.pos
        @io.read(size) || raise(EOFError, "Truncated GGUF header")
      end

      def uint32
        read(4).unpack1("L<")
      end

      def uint64
        read(8).unpack1("Q<")
      end

      def string
        size = uint64
        raise ArgumentError, "Oversized GGUF name" if size > 65_536
        read(size).force_encoding("UTF-8")
      end

      def read_field
        key = string
        type = uint32
        if FIELDS.include?(key)
          expected = %w[general.name general.architecture].include?(key) ? 8 : 4
          raise ArgumentError, "Unexpected GGUF field type for #{key}" unless type == expected
          @metadata[key] = type == 8 ? string : uint32
        else
          skip_values(type, 1)
        end
      end

      def skip_values(type, count)
        case type
        when 8 # string lengths are stored individually
          count.times { skip_bytes(uint64) }
        when 9 # array of homogeneous values
          raise ArgumentError, "Nested arrays unsupported" unless count == 1
          element = uint32
          raise ArgumentError, "Nested arrays unsupported" if element == 9
          skip_values(element, uint64)
        else
          skip_bytes(count * WIDTHS.fetch(type))
        end
      end

      def skip_bytes(size)
        raise EOFError, "Truncated GGUF field" if size > @size - @io.pos
        @io.seek(size, IO::SEEK_CUR)
      end

      def read_descriptor
        name = string
        rank = uint32
        raise ArgumentError, "Invalid tensor rank #{rank}" unless (1..4).cover?(rank)
        dimensions = read(8 * rank).unpack("Q<*")
        type = uint32
        uint64 # byte offset relative to the data section
        raise ArgumentError, "Duplicate tensor #{name}" if @tensors.key?(name)
        @tensors[name] = [dimensions, type]
      end
  end
end
