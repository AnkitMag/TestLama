using LLama;
using LLama.Common;
using LLama.Sampling;
using NAudio.Wave;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using Whisper.net;
using Whisper.net.Ggml;

namespace TestLama
{
    public sealed partial class MainWindow : Window, IDisposable
    {
        private LLamaWeights _model;
        private LLamaContext _context;
        private StatelessExecutor _executor;
        private bool _isAiReady = false;
        private WhisperFactory _whisperFactory;
        private WhisperProcessor _whisperProcessor;
        private WaveInEvent _waveIn;
        private MemoryStream _audioBuffer;
        private bool _isRecording = false;
        Stopwatch stopwatch = new Stopwatch();

        // ── Conversation history for multi-turn support ──────────────
        // Each entry: (userText, assistantJson)
        private readonly List<(string User, string Assistant)> _history = new();

        // ── Alias map — spoken variations resolved without retraining ─
        private static readonly Dictionary<string, string> _itemAliases =
            new(StringComparer.OrdinalIgnoreCase)
            {
                { "English Tea",           "Breakfast Tea" },                
                // Add more aliases here as needed
            };

        // ── System prompt — must match fine-tuning exactly ────────────
        private const string SystemPrompt =
            "Extract food order to JSON array. Fields: " +
    "Action SubAction Category Target ParentTarget " +
    "Type(Normal/Veg/Vegan/Tuna/empty) Quantity Variant Meal Allergy. " +
    "Modifiers and box items are separate objects with ParentTarget set.";

        public MainWindow()
        {
            InitializeComponent();
            Task.Run(async () => await InitializeLlamaAsync());
            Task.Run(async () => await InitializeWhisperAsync());
        }

        // ── Model initialisation ──────────────────────────────────────
        private async Task InitializeLlamaAsync()
        {
            try
            {
                // !! Update this path to your downloaded GGUF !!
                string modelPath = @"C:\Models\qwen_order_v4_q4km.gguf";

                var parameters = new ModelParams(modelPath)
                {
                    GpuLayerCount = 35,    // Set to 0 for CPU-only
                    MainGpu = 0,
                    ContextSize = 650,   // Keep small — faster inference
                    BatchSize = 512,
                    FlashAttention = true,
                };

                _model = LLamaWeights.LoadFromFile(parameters);
                _context = _model.CreateContext(parameters);
                _executor = new StatelessExecutor(_model, parameters);
                _isAiReady = true;

                Dispatcher.Invoke(() => ErrorTextBox.Text = "Model ready.");
            }
            catch (Exception ex)
            {
                Dispatcher.Invoke(() => ErrorTextBox.Text = $"Failed to load model: {ex.Message}");
            }
        }

        private async Task InitializeWhisperAsync()
        {
            string modelPath = @"C:\VoiceDriveThru\Models\ggml-small.en.bin";

            // Download model if not exists
            if (!File.Exists(modelPath))
            {
                Dispatcher.Invoke(() => ErrorTextBox.Text = "Downloading Whisper model...");
                using var modelStream = await WhisperGgmlDownloader.Default.GetGgmlModelAsync(GgmlType.TinyEn);
                using var fileStream = File.OpenWrite(modelPath);
                await modelStream.CopyToAsync(fileStream);
            }

            _whisperFactory = WhisperFactory.FromPath(modelPath);
            _whisperProcessor = _whisperFactory.CreateBuilder()
                .WithLanguage("en")
                .Build();

            Dispatcher.Invoke(() => ErrorTextBox.Text = "Model ready. Whisper ready.");
        }

        // ── Button click ──────────────────────────────────────────────


        // ── Start recording button ────────────────────────────────────
        private void StartRecording_Click(object sender, RoutedEventArgs e)
        {
            if (_isRecording) return;

            _audioBuffer = new MemoryStream();
            _waveIn = new WaveInEvent
            {
                WaveFormat = new WaveFormat(16000, 1)  // 16kHz mono — required by Whisper
            };

            _waveIn.DataAvailable += (s, args) =>
            {
                _audioBuffer.Write(args.Buffer, 0, args.BytesRecorded);
            };

            _waveIn.StartRecording();
            _isRecording = true;
            ErrorTextBox.Text = "Recording... speak now.";
        }

        // ── Stop recording + transcribe + send to model ───────────────
        private async void StopRecording_Click(object sender, RoutedEventArgs e)
        {
            if (!_isRecording) return;

            _waveIn.StopRecording();
            stopwatch.Reset();
            stopwatch.Start();
            _history.Clear();
            _isRecording = false;
            ErrorTextBox.Text = "Transcribing...";

            byte[] audioData = _audioBuffer.ToArray();

            // Build a WAV stream with header using the wave format that was used for recording
            using var wavStream = new MemoryStream();
            using (var writer = new WaveFileWriter(new NonDisposingStreamWrapper(wavStream), _waveIn.WaveFormat))
            {
                writer.Write(audioData, 0, audioData.Length);
                writer.Flush();
            }
            // wavStream still usable
            wavStream.Position = 0;

            // Transcribe
            string transcribed = "";
            await foreach (var segment in _whisperProcessor.ProcessAsync(wavStream))
            {
                transcribed += segment.Text;
            }

            transcribed = transcribed.Trim();
            ErrorTextBox.Text = $"Heard: {transcribed}";

            if (!string.IsNullOrWhiteSpace(transcribed))
            {
                PromptTextBox.Text = transcribed;
                await RunInference();
            }
        }

        private async void Button_Click(object sender, RoutedEventArgs e)
        {
            if (!_isAiReady)
            {
                ErrorTextBox.Text = "Model is still loading, please wait...";
                return;
            }

            var btn = sender as Button;
            try
            {
                btn!.IsEnabled = false;
                await RunInference();
            }
            catch (Exception ex)
            {
                ErrorTextBox.Text = ex.Message;
            }
            finally
            {
                if (btn != null) btn.IsEnabled = true;
            }
        }

        // ── Clear order button — resets conversation context ──────────
        private void ClearOrder_Click(object sender, RoutedEventArgs e)
        {
            _history.Clear();
            OutputTextBox.Text = string.Empty;
            PromptTextBox.Text = string.Empty;
            ErrorTextBox.Text = "Order cleared. Ready for new order.";
        }

        // ── Core inference ────────────────────────────────────────────
        private async Task RunInference()
        {
            // Keep only last 3 turns to prevent context overflow
            if (_history.Count > 3)
                _history.RemoveAt(0);

            string userInput = PromptTextBox.Text.Trim();
            if (string.IsNullOrWhiteSpace(userInput)) return;

            // Build prompt — include history for multi-turn support
            string prompt = BuildPrompt(userInput);

            var inferenceParams = new InferenceParams()
            {
                MaxTokens = 500,
                AntiPrompts = new[] { "<|im_end|>", "<|im_start|>" },
                OverflowStrategy = ContextOverflowStrategy.TruncateAndReprefill,
                SamplingPipeline = new DefaultSamplingPipeline()
                {
                    Temperature = 0.0f,   // Greedy — fastest and most consistent for JSON
                    TopK = 1,
                    TopP = 1.0f,
                }
            };

            var result = new StringBuilder();
            
            OutputTextBox.Text = "Processing...";

            await Task.Run(async () =>
            {
                await foreach (var token in _executor.InferAsync(prompt, inferenceParams))
                    result.Append(token);
            });

            stopwatch.Stop();

            // Clean up response
            string raw = result.ToString()
                .Replace("<|im_end|>", "")
                .Replace("<|im_start|>", "")
                .Trim();

            // Safety net — repair unclosed JSON array
            if (raw.StartsWith("[") && !raw.TrimEnd().EndsWith("]"))
                raw += "]";

            // Normalise aliases and pretty-print
            string display = TryParseAndNormalize(raw, out string pretty) ? pretty : raw;

            // Save to history for multi-turn
            _history.Add((userInput, raw));

            // Auto-clear history if this was a non-order input
            // (model returned [] meaning no order detected)
            if (raw.Trim() == "[]")
                _history.Clear();

            OutputTextBox.Text = display;
            ErrorTextBox.Text = $"Done in {stopwatch.ElapsedMilliseconds} ms  " +
                                  $"| History turns: {_history.Count}";
        }

        // ── Prompt builder — handles single and multi-turn ────────────
        private string BuildPrompt(string userInput)
        {
            var sb = new StringBuilder();
            sb.Append($"<|im_start|>system\n{SystemPrompt}<|im_end|>\n");

            // Include previous turns (multi-turn context)
            foreach (var (user, assistant) in _history)
            {
                sb.Append($"<|im_start|>user\n{user}<|im_end|>\n");
                sb.Append($"<|im_start|>assistant\n{assistant}<|im_end|>\n");
            }

            // Current turn
            sb.Append($"<|im_start|>user\n{userInput}<|im_end|>\n");
            sb.Append("<|im_start|>assistant\n");

            return sb.ToString();
        }

        // ── JSON parser + alias normaliser ────────────────────────────
        private bool TryParseAndNormalize(string json, out string pretty)
        {
            pretty = json;
            try
            {
                using var doc = JsonDocument.Parse(json);

                using var stream = new System.IO.MemoryStream();
                using var writer = new Utf8JsonWriter(stream, new JsonWriterOptions { Indented = true });

                writer.WriteStartArray();
                foreach (var element in doc.RootElement.EnumerateArray())
                {
                    writer.WriteStartObject();
                    foreach (var prop in element.EnumerateObject())
                    {
                        // Resolve item aliases in Target field
                        if (prop.Name == "Target" && prop.Value.ValueKind == JsonValueKind.String)
                        {
                            string target = prop.Value.GetString()!;
                            string resolved = _itemAliases.TryGetValue(target, out var canonical)
                                ? canonical : target;
                            writer.WriteString(prop.Name, resolved);
                        }
                        else
                        {
                            prop.WriteTo(writer);
                        }
                    }
                    writer.WriteEndObject();
                }
                writer.WriteEndArray();
                writer.Flush();

                pretty = Encoding.UTF8.GetString(stream.ToArray());
                return true;
            }
            catch
            {
                return false;
            }
        }

        public void Dispose()
        {
            _context?.Dispose();
            _model?.Dispose();
            _waveIn?.Dispose();
            _whisperProcessor?.Dispose();
            _whisperFactory?.Dispose();
            _audioBuffer?.Dispose();
            _context?.Dispose();
            _model?.Dispose();
        }
    }

    // C#
    class NonDisposingStreamWrapper : Stream
    {
        private readonly Stream _inner;
        public NonDisposingStreamWrapper(Stream inner) => _inner = inner;
        public override bool CanRead => _inner.CanRead;
        public override bool CanSeek => _inner.CanSeek;
        public override bool CanWrite => _inner.CanWrite;
        public override long Length => _inner.Length;
        public override long Position { get => _inner.Position; set => _inner.Position = value; }
        public override void Flush() => _inner.Flush();
        public override int Read(byte[] buffer, int offset, int count) => _inner.Read(buffer, offset, count);
        public override long Seek(long offset, SeekOrigin origin) => _inner.Seek(offset, origin);
        public override void SetLength(long value) => _inner.SetLength(value);
        public override void Write(byte[] buffer, int offset, int count) => _inner.Write(buffer, offset, count);
        protected override void Dispose(bool disposing) { /* deliberately do not dispose _inner */ }
    }
}