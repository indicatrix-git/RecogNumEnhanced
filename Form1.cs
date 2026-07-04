// ============================================================================
//  RecogNum – rozpoznávanie číslic 0–9 a veľkých písmen A–Z
//  pomocou backpropagation neurónovej siete (100 vstupov → skryté → 36 výstupov)
//
//  Celý projekt je zámerne v JEDNOM súbore:
//    - Program (vstupný bod aplikácie)
//    - Form1 (celé UI vytvárané v kóde – žiadny *.Designer.cs, žiadny *.resx)
//    - BackpropNetwork (neurónová sieť s backpropagation + momentum)
//    - TrainingData (36 tréningových vzorov 10×10 ako čitateľné "ASCII-art" reťazce)
//
//  Opravy oproti pôvodnej verzii:
//    1. Bias váhy výstupnej vrstvy sa pri učení NEaktualizovali (cyklus končil
//       na hiddenNeurons namiesto hiddenNeurons + 1) – opravené.
//    2. "Šum" v setNetworkInputs v skutočnosti nič nerobil
//       (inputs[i] = (inputs[i]==0) ? 0 : 1 hodnotu nemení) – teraz pixel naozaj preklápa.
//    3. Učenie končilo, keď MSE JEDNÉHO náhodného vzoru kleslo pod prah – sieť
//       mohla skončiť nedoučená. Teraz sa kontroluje priemerné MSE celej epochy
//       + 100 % úspešnosť klasifikácie všetkých tréningových vzorov + limit epoch.
//    4. Sieť sa trénovala nanovo pri KAŽDOM kliknutí na Rozpoznať – teraz sa
//       natrénuje raz (na pozadí, s priebehom) a potom sa iba používa.
//    5. new Random() sa vytváral opakovane – teraz jediná inštancia.
//    6. Pri rozpoznávaní sa kreslený vzor najprv vycentruje (bounding box do stredu
//       mriežky) a sieť je trénovaná aj na posunutých a zašumených vzoroch,
//       takže toleruje nepresné/neúplné kreslenie.
//    7. Výsledok sa zobrazí len pri dostatočnej istote, inak "?".
// ============================================================================

using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace RecogNum
{
    // ------------------------------------------------------------------ Program
    internal static class Program
    {
        [STAThread]
        private static void Main()
        {
            ApplicationConfiguration.Initialize();   // moderná náhrada EnableVisualStyles() atď.
            Application.Run(new Form1());
        }
    }

    // ------------------------------------------------------- BackpropNetwork
    /// <summary>
    /// Klasická dopredná neurónová sieť 1 skrytá vrstva, sigmoid,
    /// učenie backpropagation s momentom. Bias je realizovaný ako
    /// extra "neurón" s konštantnou hodnotou 1 na konci poľa.
    /// </summary>
    public sealed class BackpropNetwork
    {
        public int Inputs  { get; }
        public int Hidden  { get; }
        public int Outputs { get; }

        private readonly double[] _in;      // [Inputs + 1]  (posledný = bias 1.0)
        private readonly double[] _hid;     // [Hidden + 1]  (posledný = bias 1.0)
        private readonly double[] _out;     // [Outputs]

        private readonly double[,] _wHI;    // váhy vstup → skrytá   [Hidden, Inputs+1]
        private readonly double[,] _wOH;    // váhy skrytá → výstup  [Outputs, Hidden+1]
        private readonly double[,] _dHI;    // posledné zmeny váh (momentum)
        private readonly double[,] _dOH;

        private readonly Random _rng;

        public double LearningRate { get; set; } = 0.25;
        public double Momentum     { get; set; } = 0.80;

        public BackpropNetwork(int inputs, int hidden, int outputs, int seed)
        {
            Inputs = inputs; Hidden = hidden; Outputs = outputs;
            _rng = new Random(seed);

            _in  = new double[inputs + 1];
            _hid = new double[hidden + 1];
            _out = new double[outputs];
            _in[inputs]  = 1.0;             // bias
            _hid[hidden] = 1.0;             // bias

            _wHI = new double[hidden, inputs + 1];
            _wOH = new double[outputs, hidden + 1];
            _dHI = new double[hidden, inputs + 1];
            _dOH = new double[outputs, hidden + 1];

            InitWeights();
        }

        public void InitWeights()
        {
            for (int h = 0; h < Hidden; h++)
                for (int i = 0; i <= Inputs; i++)
                { _wHI[h, i] = _rng.NextDouble() - 0.5; _dHI[h, i] = 0.0; }

            for (int o = 0; o < Outputs; o++)
                for (int h = 0; h <= Hidden; h++)
                { _wOH[o, h] = _rng.NextDouble() - 0.5; _dOH[o, h] = 0.0; }
        }

        /// <summary>Dopredný prechod – vráti kópiu výstupného vektora.</summary>
        public double[] FeedForward(double[] pattern)
        {
            for (int i = 0; i < Inputs; i++) _in[i] = pattern[i];

            for (int h = 0; h < Hidden; h++)
            {
                double sum = 0.0;
                for (int i = 0; i <= Inputs; i++) sum += _wHI[h, i] * _in[i];
                _hid[h] = Sigmoid(sum);
            }

            for (int o = 0; o < Outputs; o++)
            {
                double sum = 0.0;
                for (int h = 0; h <= Hidden; h++) sum += _wOH[o, h] * _hid[h];
                _out[o] = Sigmoid(sum);
            }

            return (double[])_out.Clone();
        }

        /// <summary>
        /// Jeden krok učenia (forward + backpropagation vrátane bias váh).
        /// Vráti MSE daného vzoru.
        /// </summary>
        public double TrainSample(double[] pattern, double[] target)
        {
            FeedForward(pattern);

            var errOut = new double[Outputs];
            var errHid = new double[Hidden];

            for (int o = 0; o < Outputs; o++)
                errOut[o] = (target[o] - _out[o]) * SigmoidDerivative(_out[o]);

            for (int h = 0; h < Hidden; h++)
            {
                double sum = 0.0;
                for (int o = 0; o < Outputs; o++) sum += errOut[o] * _wOH[o, h];
                errHid[h] = sum * SigmoidDerivative(_hid[h]);
            }

            // váhy skrytá → výstup (vrátane biasu, t. j. h <= Hidden  ← pôvodná chyba)
            for (int o = 0; o < Outputs; o++)
                for (int h = 0; h <= Hidden; h++)
                {
                    double delta = LearningRate * errOut[o] * _hid[h] + Momentum * _dOH[o, h];
                    _wOH[o, h] += delta;
                    _dOH[o, h] = delta;
                }

            // váhy vstup → skrytá (vrátane biasu)
            for (int h = 0; h < Hidden; h++)
                for (int i = 0; i <= Inputs; i++)
                {
                    double delta = LearningRate * errHid[h] * _in[i] + Momentum * _dHI[h, i];
                    _wHI[h, i] += delta;
                    _dHI[h, i] = delta;
                }

            double mse = 0.0;
            for (int o = 0; o < Outputs; o++)
            {
                double e = target[o] - _out[o];
                mse += e * e;
            }
            return mse / Outputs;
        }

        public static int ArgMax(double[] v)
        {
            int best = 0;
            for (int i = 1; i < v.Length; i++) if (v[i] > v[best]) best = i;
            return best;
        }

        private static double Sigmoid(double x)
        {
            if (x < -60.0) return 0.0;      // ochrana pred pretečením Math.Exp
            if (x >  60.0) return 1.0;
            return 1.0 / (1.0 + Math.Exp(-x));
        }
        private static double SigmoidDerivative(double activated) => activated * (1.0 - activated);
    }

    // --------------------------------------------------------- TrainingData
    /// <summary>
    /// Tréningové vzory 10×10 pre znaky 0–9 a A–Z zapísané čitateľne:
    /// '#' = aktívny pixel, '.' = neaktívny. Číslica 0 má diagonálu,
    /// aby sa dala odlíšiť od písmena O.
    /// </summary>
    public static class TrainingData
    {
        public const int GridSize = 10;
        public const string Classes = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";

        private static readonly string[][] Glyphs =
        {
            new[] { // 0 (s diagonálou, aby sa líšila od O)
                "..######..",
                ".#......#.",
                ".#.....##.",
                ".#....#.#.",
                ".#...#..#.",
                ".#..#...#.",
                ".#.#....#.",
                ".##.....#.",
                ".#......#.",
                "..######..",
            },
            new[] { // 1
                "....#.....",
                "...##.....",
                "..#.#.....",
                "....#.....",
                "....#.....",
                "....#.....",
                "....#.....",
                "....#.....",
                "....#.....",
                "..######..",
            },
            new[] { // 2
                "..######..",
                ".#......#.",
                "........#.",
                ".......#..",
                "......#...",
                ".....#....",
                "....#.....",
                "...#......",
                "..#.......",
                ".########.",
            },
            new[] { // 3
                "..######..",
                ".#......#.",
                "........#.",
                "........#.",
                "...#####..",
                "........#.",
                "........#.",
                "........#.",
                ".#......#.",
                "..######..",
            },
            new[] { // 4
                "......##..",
                ".....#.#..",
                "....#..#..",
                "...#...#..",
                "..#....#..",
                ".#.....#..",
                ".########.",
                ".......#..",
                ".......#..",
                ".......#..",
            },
            new[] { // 5
                ".########.",
                ".#........",
                ".#........",
                ".#........",
                ".#######..",
                "........#.",
                "........#.",
                "........#.",
                ".#......#.",
                "..######..",
            },
            new[] { // 6
                "..######..",
                ".#......#.",
                ".#........",
                ".#........",
                ".#######..",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                "..######..",
            },
            new[] { // 7
                ".########.",
                "........#.",
                ".......#..",
                ".......#..",
                "......#...",
                "......#...",
                ".....#....",
                ".....#....",
                "....#.....",
                "....#.....",
            },
            new[] { // 8
                "..######..",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                "..######..",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                "..######..",
            },
            new[] { // 9
                "..######..",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                "..#######.",
                "........#.",
                "........#.",
                "........#.",
                ".#......#.",
                "..######..",
            },
            new[] { // A
                "...####...",
                "..#....#..",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".########.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
            },
            new[] { // B
                ".#######..",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#######..",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#######..",
            },
            new[] { // C
                "..######..",
                ".#......#.",
                ".#........",
                ".#........",
                ".#........",
                ".#........",
                ".#........",
                ".#........",
                ".#......#.",
                "..######..",
            },
            new[] { // D
                ".######...",
                ".#.....#..",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#.....#..",
                ".######...",
            },
            new[] { // E
                ".########.",
                ".#........",
                ".#........",
                ".#........",
                ".######...",
                ".#........",
                ".#........",
                ".#........",
                ".#........",
                ".########.",
            },
            new[] { // F
                ".########.",
                ".#........",
                ".#........",
                ".#........",
                ".######...",
                ".#........",
                ".#........",
                ".#........",
                ".#........",
                ".#........",
            },
            new[] { // G
                "..######..",
                ".#......#.",
                ".#........",
                ".#........",
                ".#........",
                ".#...####.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                "..######..",
            },
            new[] { // H
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".########.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
            },
            new[] { // I
                "..######..",
                "....#.....",
                "....#.....",
                "....#.....",
                "....#.....",
                "....#.....",
                "....#.....",
                "....#.....",
                "....#.....",
                "..######..",
            },
            new[] { // J
                "....#####.",
                ".......#..",
                ".......#..",
                ".......#..",
                ".......#..",
                ".......#..",
                ".......#..",
                ".#.....#..",
                ".#.....#..",
                "..#####...",
            },
            new[] { // K
                ".#.....#..",
                ".#....#...",
                ".#...#....",
                ".#..#.....",
                ".###......",
                ".#..#.....",
                ".#...#....",
                ".#....#...",
                ".#.....#..",
                ".#......#.",
            },
            new[] { // L
                ".#........",
                ".#........",
                ".#........",
                ".#........",
                ".#........",
                ".#........",
                ".#........",
                ".#........",
                ".#........",
                ".########.",
            },
            new[] { // M
                ".#......#.",
                ".##....##.",
                ".#.#..#.#.",
                ".#..##..#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
            },
            new[] { // N
                ".#......#.",
                ".##.....#.",
                ".#.#....#.",
                ".#..#...#.",
                ".#...#..#.",
                ".#....#.#.",
                ".#.....##.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
            },
            new[] { // O
                "..######..",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                "..######..",
            },
            new[] { // P
                ".#######..",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#######..",
                ".#........",
                ".#........",
                ".#........",
                ".#........",
                ".#........",
            },
            new[] { // Q
                "..######..",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#...#..#.",
                ".#....#.#.",
                ".#.....#..",
                "..#####.#.",
            },
            new[] { // R
                ".#######..",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#######..",
                ".#..#.....",
                ".#...#....",
                ".#....#...",
                ".#.....#..",
                ".#......#.",
            },
            new[] { // S
                "..######..",
                ".#......#.",
                ".#........",
                ".#........",
                "..######..",
                "........#.",
                "........#.",
                "........#.",
                ".#......#.",
                "..######..",
            },
            new[] { // T
                ".########.",
                "....#.....",
                "....#.....",
                "....#.....",
                "....#.....",
                "....#.....",
                "....#.....",
                "....#.....",
                "....#.....",
                "....#.....",
            },
            new[] { // U
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                "..######..",
            },
            new[] { // V
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                "..#....#..",
                "..#....#..",
                "..#....#..",
                "...#..#...",
                "...#..#...",
                "....##....",
            },
            new[] { // W
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#......#.",
                ".#..##..#.",
                ".#.#..#.#.",
                ".##....##.",
                ".#......#.",
            },
            new[] { // X
                ".#......#.",
                ".#......#.",
                "..#....#..",
                "...#..#...",
                "....##....",
                "....##....",
                "...#..#...",
                "..#....#..",
                ".#......#.",
                ".#......#.",
            },
            new[] { // Y
                ".#......#.",
                ".#......#.",
                "..#....#..",
                "...#..#...",
                "....##....",
                "....#.....",
                "....#.....",
                "....#.....",
                "....#.....",
                "....#.....",
            },
            new[] { // Z
                ".########.",
                "........#.",
                ".......#..",
                "......#...",
                ".....#....",
                "....#.....",
                "...#......",
                "..#.......",
                ".#........",
                ".########.",
            },
        };

        public static int ClassCount => Classes.Length;

        /// <summary>Vzor triedy ako vektor 100 hodnôt 0/1 (riadok po riadku).</summary>
        public static double[] GetPattern(int classIndex)
        {
            var g = Glyphs[classIndex];
            var v = new double[GridSize * GridSize];
            for (int r = 0; r < GridSize; r++)
                for (int c = 0; c < GridSize; c++)
                    v[r * GridSize + c] = g[r][c] == '#' ? 1.0 : 0.0;
            return v;
        }

        /// <summary>One-hot cieľový vektor pre danú triedu.</summary>
        public static double[] GetTarget(int classIndex)
        {
            var t = new double[ClassCount];
            t[classIndex] = 1.0;
            return t;
        }
    }

    // ----------------------------------------------------------------- Form1
    public sealed class Form1 : Form
    {
        private const int GridSize   = TrainingData.GridSize;
        private const int CellSize   = 34;
        private const int CellGap    = 2;

        private static readonly Color CellOff = Color.FromArgb(232, 232, 232);
        private static readonly Color CellOn  = Color.CornflowerBlue;

        private readonly Button[,] _grid = new Button[GridSize, GridSize];

        private Label       _resultLabel  = null!;
        private Label       _statusLabel  = null!;
        private Label       _detailLabel  = null!;
        private ProgressBar _progressBar  = null!;
        private Button      _btnRecognize = null!;
        private Button      _btnClear     = null!;
        private Button      _btnRetrain   = null!;
        private Button      _btnShow      = null!;
        private ComboBox    _cmbPattern   = null!;
        private Button      _btnLearn     = null!;
        private Button      _btnForget    = null!;
        private Label       _lblUserInfo  = null!;
        private TrackBar    _noiseSlider  = null!;
        private Label       _noiseValue   = null!;

        // Vlastné (používateľom nakreslené) tréningové vzory + kam sa ukladajú.
        private readonly List<(int cls, double[] pattern)> _userSamples = new();
        private static readonly string UserSamplesPath = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "RecogNum", "user_samples.txt");

        private BackpropNetwork? _network;
        private bool _paintValue;                       // hodnota "štetca" pri ťahaní myšou
        private CancellationTokenSource? _trainCts;

        public Form1()
        {
            InitializeUi();
            LoadUserSamples();
            UpdateUserInfo();
            Load        += async (_, _) => await TrainAsync();
            FormClosing += (_, _) => { _trainCts?.Cancel(); _trainCts?.Dispose(); };
        }

        // -------------------------------------------------------------- UI
        private void InitializeUi()
        {
            Text            = "RecogNum – rozpoznávanie 0–9 a A–Z";
            FormBorderStyle = FormBorderStyle.FixedSingle;
            MaximizeBox     = false;
            StartPosition   = FormStartPosition.CenterScreen;
            Font            = new Font("Segoe UI", 9F);
            ClientSize      = new Size(760, 525);

            int gridPixels = GridSize * (CellSize + CellGap) - CellGap;

            // --- kresliaca mriežka 10×10 -------------------------------------
            var gridBox = new GroupBox
            {
                Text     = "Nakresli znak",
                Location = new Point(15, 10),
                Size     = new Size(gridPixels + 24, gridPixels + 32),
            };
            Controls.Add(gridBox);

            for (int r = 0; r < GridSize; r++)
            {
                for (int c = 0; c < GridSize; c++)
                {
                    var btn = new Button
                    {
                        Location  = new Point(12 + c * (CellSize + CellGap), 20 + r * (CellSize + CellGap)),
                        Size      = new Size(CellSize, CellSize),
                        BackColor = CellOff,
                        FlatStyle = FlatStyle.Flat,
                        TabStop   = false,
                    };
                    btn.FlatAppearance.BorderColor = Color.Silver;

                    // klik = prepnutie bunky; ťahanie so stlačeným tlačidlom = kreslenie
                    btn.MouseDown += (s, e) =>
                    {
                        if (e.Button != MouseButtons.Left) return;
                        var b = (Button)s!;
                        _paintValue = b.BackColor != CellOn;      // režim štetca podľa prvej bunky
                        SetCell(b, _paintValue);
                        b.Capture = false;                        // umožní MouseEnter na ďalších bunkách
                    };
                    btn.MouseEnter += (s, _) =>
                    {
                        if (MouseButtons == MouseButtons.Left)
                            SetCell((Button)s!, _paintValue);
                    };

                    gridBox.Controls.Add(btn);
                    _grid[r, c] = btn;
                }
            }

            // --- pravý panel s výsledkom a ovládaním -------------------------
            var resultBox = new GroupBox
            {
                Text     = "Výsledok",
                Location = new Point(gridBox.Right + 15, 10),
                Size     = new Size(ClientSize.Width - gridBox.Right - 30, 230),
            };
            Controls.Add(resultBox);

            _resultLabel = new Label
            {
                Dock      = DockStyle.Fill,
                Font      = new Font("Segoe UI", 96F, FontStyle.Bold),
                TextAlign = ContentAlignment.MiddleCenter,
                Text      = "–",
            };
            resultBox.Controls.Add(_resultLabel);

            _detailLabel = new Label
            {
                Location  = new Point(resultBox.Left, resultBox.Bottom + 6),
                Size      = new Size(resultBox.Width, 34),
                TextAlign = ContentAlignment.TopCenter,
                Text      = "",
            };
            Controls.Add(_detailLabel);

            _btnRecognize = new Button
            {
                Location = new Point(resultBox.Left, _detailLabel.Bottom + 4),
                Size     = new Size(resultBox.Width, 34),
                Text     = "Rozpoznať",
                Enabled  = false,
            };
            _btnRecognize.Click += (_, _) => Recognize();
            Controls.Add(_btnRecognize);

            _btnClear = new Button
            {
                Location = new Point(resultBox.Left, _btnRecognize.Bottom + 6),
                Size     = new Size((resultBox.Width - 6) / 2, 30),
                Text     = "Vymazať",
            };
            _btnClear.Click += (_, _) => ClearGrid();
            Controls.Add(_btnClear);

            _btnRetrain = new Button
            {
                Location = new Point(_btnClear.Right + 6, _btnClear.Top),
                Size     = new Size(resultBox.Width - _btnClear.Width - 6, 30),
                Text     = "Pretrénovať sieť",
                Enabled  = false,
            };
            _btnRetrain.Click += async (_, _) => await TrainAsync();
            Controls.Add(_btnRetrain);

            _cmbPattern = new ComboBox
            {
                Location      = new Point(resultBox.Left, _btnClear.Bottom + 6),
                Size          = new Size((resultBox.Width - 6) / 2, 28),
                DropDownStyle = ComboBoxStyle.DropDownList,
            };
            foreach (char ch in TrainingData.Classes) _cmbPattern.Items.Add(ch.ToString());
            _cmbPattern.SelectedIndex = 0;
            Controls.Add(_cmbPattern);

            _btnShow = new Button
            {
                Location = new Point(_cmbPattern.Right + 6, _cmbPattern.Top),
                Size     = new Size(resultBox.Width - _cmbPattern.Width - 6, 28),
                Text     = "Zobraziť vzor",
            };
            _btnShow.Click += (_, _) => ShowPattern(_cmbPattern.SelectedIndex);
            Controls.Add(_btnShow);

            // --- režim učenia: pridať nakreslený znak ako vlastný vzor -------
            _btnLearn = new Button
            {
                Location = new Point(resultBox.Left, _cmbPattern.Bottom + 8),
                Size     = new Size((int)(resultBox.Width * 0.62), 30),
                Text     = "Naučiť nakreslený znak",
                Enabled  = false,
            };
            _btnLearn.Click += async (_, _) => await LearnCurrentAsync();
            Controls.Add(_btnLearn);

            _btnForget = new Button
            {
                Location = new Point(_btnLearn.Right + 6, _btnLearn.Top),
                Size     = new Size(resultBox.Width - _btnLearn.Width - 6, 30),
                Text     = "Zabudnúť vlastné",
                Enabled  = false,
            };
            _btnForget.Click += async (_, _) => await ForgetUserSamplesAsync();
            Controls.Add(_btnForget);

            _lblUserInfo = new Label
            {
                Location  = new Point(resultBox.Left, _btnLearn.Bottom + 4),
                Size      = new Size(resultBox.Width, 18),
                Text      = "Vlastné vzory: 0",
            };
            Controls.Add(_lblUserInfo);

            // --- posuvník miery zašumenia pre tréning ------------------------
            var noiseTitle = new Label
            {
                Location  = new Point(resultBox.Left, _lblUserInfo.Bottom + 8),
                Size      = new Size(200, 18),
                Text      = "Zašumenie tréningu:",
            };
            Controls.Add(noiseTitle);

            _noiseValue = new Label
            {
                Location  = new Point(resultBox.Left + resultBox.Width - 130, _lblUserInfo.Bottom + 8),
                Size      = new Size(130, 18),
                TextAlign = ContentAlignment.TopRight,
                Text      = "10 %",
            };
            Controls.Add(_noiseValue);

            _noiseSlider = new TrackBar
            {
                Location      = new Point(resultBox.Left - 6, noiseTitle.Bottom + 2),
                Size          = new Size(resultBox.Width + 12, 40),
                Minimum       = 0,
                Maximum       = 25,
                Value         = 10,
                TickFrequency = 5,
                SmallChange   = 1,
                LargeChange   = 5,
                TabStop       = false,
            };
            _noiseSlider.ValueChanged += (_, _) =>
            {
                _noiseValue.Text = $"{_noiseSlider.Value} %";
                if (_btnRetrain.Enabled)
                    _statusLabel.Text = $"Zmenená miera zašumenia na {_noiseSlider.Value} %. Klikni na „Pretrénovať sieť“.";
            };
            Controls.Add(_noiseSlider);

            // --- stavový riadok + progres ------------------------------------
            _progressBar = new ProgressBar
            {
                Location = new Point(15, gridBox.Bottom + 8),
                Size     = new Size(gridBox.Width, 14),
                Minimum  = 0,
                Maximum  = 100,
            };
            Controls.Add(_progressBar);

            _statusLabel = new Label
            {
                Location = new Point(15, _progressBar.Bottom + 4),
                Size     = new Size(gridBox.Width, 36),
                Text     = "Pripravujem…",
            };
            Controls.Add(_statusLabel);
        }

        private static void SetCell(Button b, bool active) =>
            b.BackColor = active ? CellOn : CellOff;

        private void ClearGrid()
        {
            foreach (var b in _grid) b.BackColor = CellOff;
            _resultLabel.Text = "–";
            _detailLabel.Text = "";
        }

        private void ShowPattern(int classIndex)
        {
            var p = TrainingData.GetPattern(classIndex);
            for (int r = 0; r < GridSize; r++)
                for (int c = 0; c < GridSize; c++)
                    SetCell(_grid[r, c], p[r * GridSize + c] > 0.5);
            _resultLabel.Text = "–";
            _detailLabel.Text = "";
        }

        /// <summary>Prečíta mriežku do vektora 100 hodnôt 0/1.</summary>
        private double[] ReadGrid()
        {
            var v = new double[GridSize * GridSize];
            for (int r = 0; r < GridSize; r++)
                for (int c = 0; c < GridSize; c++)
                    v[r * GridSize + c] = _grid[r, c].BackColor == CellOn ? 1.0 : 0.0;
            return v;
        }

        // -------------------------------------------------- predspracovanie
        /// <summary>
        /// Vycentruje nakreslený vzor – bounding box aktívnych pixelov sa
        /// posunie do stredu mriežky. Sieť tak nezáleží na tom, kde presne
        /// v mriežke používateľ znak nakreslil.
        /// </summary>
        private static double[] CenterPattern(double[] src)
        {
            int minR = int.MaxValue, maxR = -1, minC = int.MaxValue, maxC = -1;

            for (int r = 0; r < GridSize; r++)
                for (int c = 0; c < GridSize; c++)
                    if (src[r * GridSize + c] > 0.5)
                    {
                        if (r < minR) minR = r;
                        if (r > maxR) maxR = r;
                        if (c < minC) minC = c;
                        if (c > maxC) maxC = c;
                    }

            if (maxR < 0) return src;   // prázdna mriežka

            int dr = (GridSize - (maxR - minR + 1)) / 2 - minR;
            int dc = (GridSize - (maxC - minC + 1)) / 2 - minC;
            if (dr == 0 && dc == 0) return src;

            var dst = new double[src.Length];
            for (int r = minR; r <= maxR; r++)
                for (int c = minC; c <= maxC; c++)
                    if (src[r * GridSize + c] > 0.5)
                        dst[(r + dr) * GridSize + (c + dc)] = 1.0;
            return dst;
        }

        /// <summary>Posun vzoru o (dr, dc); vráti null, ak by sa pixely orezali.</summary>
        private static double[]? ShiftPattern(double[] src, int dr, int dc)
        {
            var dst = new double[src.Length];
            for (int r = 0; r < GridSize; r++)
                for (int c = 0; c < GridSize; c++)
                {
                    if (src[r * GridSize + c] < 0.5) continue;
                    int nr = r + dr, nc = c + dc;
                    if (nr < 0 || nr >= GridSize || nc < 0 || nc >= GridSize) return null;
                    dst[nr * GridSize + nc] = 1.0;
                }
            return dst;
        }

        // ---------------------------------------------------------- učenie
        private async Task TrainAsync()
        {
            // zruš prípadný bežiaci tréning
            _trainCts?.Cancel();
            _trainCts?.Dispose();
            _trainCts = new CancellationTokenSource();
            var token = _trainCts.Token;

            _btnRecognize.Enabled = false;
            _btnRetrain.Enabled   = false;
            _btnLearn.Enabled     = false;
            _btnForget.Enabled    = false;
            _resultLabel.Text     = "–";
            _detailLabel.Text     = "";
            _statusLabel.Text     = "Trénujem neurónovú sieť…";
            _progressBar.Style    = ProgressBarStyle.Marquee;

            double noiseLevel = _noiseSlider.Value / 100.0;   // 0.00 – 0.25

            // snímka vlastných vzorov (kópia) pre vlákno na pozadí
            var userSamples = _userSamples
                .Select(s => (s.cls, (double[])s.pattern.Clone()))
                .ToList();

            // Progress callback beží na UI vlákne; po zavretí formulára ho ignoruj.
            var progress = new Progress<(int epoch, double mse)>(p =>
            {
                if (!IsDisposed)
                    _statusLabel.Text = $"Trénujem… epocha {p.epoch}, MSE = {p.mse:F5}";
            });

            // Tréning na pozadí. Zrušenie NEROBÍME cez výnimku, ale návratom net == null,
            // takže sa v ladiacom režime nezastavuje na „first-chance“ výnimke.
            var result = await Task.Run(() => TrainNetwork(progress, token, noiseLevel, userSamples));

            // Formulár sa medzičasom zavrel alebo sa spustil nový tréning → ticho skonči.
            if (IsDisposed || token.IsCancellationRequested || result.net == null)
                return;

            _network              = result.net;
            _progressBar.Style    = ProgressBarStyle.Blocks;
            _progressBar.Value    = 100;
            _statusLabel.Text     = result.converged
                ? $"Sieť natrénovaná ({result.epochs} epoch, MSE = {result.mse:F5}). Nakresli znak a klikni na Rozpoznať."
                : $"Tréning ukončený po {result.epochs} epochách (MSE = {result.mse:F5}). Nakresli znak a klikni na Rozpoznať.";
            _btnRecognize.Enabled = true;
            _btnRetrain.Enabled   = true;
            _btnLearn.Enabled     = true;
            _btnForget.Enabled    = _userSamples.Count > 0;
        }

        /// <summary>
        /// Natrénuje sieť na 36 základných vzoroch + ich posunoch o 1 pixel
        /// (augmentácia) a s malým náhodným šumom.
        ///
        /// Zastavovacie kritérium sa vyhodnocuje na ČISTÝCH 36 základných vzoroch
        /// (nie na zašumených) — to je deterministické a monotónne, takže slučka
        /// spoľahlivo skončí. Predtým sa prah kontroloval na zašumenom MSE, ktoré
        /// náhodne poskakovalo nad hranicu, a tréning tak dobiehal až po MaxEpochs
        /// (pocitovo „donekonečna“).
        ///
        /// Vráti net == null, ak bol tréning zrušený (zatváranie formulára).
        /// </summary>
        private static (BackpropNetwork? net, int epochs, double mse, bool converged) TrainNetwork(
            IProgress<(int, double)> progress, CancellationToken token, double noiseLevel,
            List<(int cls, double[] pattern)> userSamples)
        {
            const int    HiddenNeurons = 80;
            const int    MaxEpochs     = 1000;     // tvrdý strop → tréning vždy skončí za pár sekúnd
            const double TargetMse     = 0.004;    // prah na čistých vzoroch
            const double LearningRate  = 0.20;
            const double MomentumVal   = 0.60;     // nižší moment = stabilnejšie učenie

            // Miera augmentácie odvodená od posuvníka. Pri každom vzore sa náhodne
            // zvolí intenzita v intervale [0, max], takže sieť vidí čisté aj silno
            // zašumené verzie – to je kľúčové, aby rozpoznala aj neúplné vzory.
            double flipMax = Math.Max(0.0, noiseLevel);          // preklopenie ľubovoľného pixelu
            double dropMax = Math.Min(0.9, noiseLevel * 2.5);    // vymazanie aktívnych pixelov (neúplný ťah)

            int inputs  = GridSize * GridSize;
            int classes = TrainingData.ClassCount;

            var rng = new Random(12345);
            var net = new BackpropNetwork(inputs, HiddenNeurons, classes, seed: 42)
            {
                LearningRate = LearningRate,
                Momentum     = MomentumVal,
            };

            // čisté základné vzory (na vyhodnotenie zastavenia) + augmentovaná tréningová množina
            var basePatterns = new double[classes][];
            var baseTargets  = new double[classes][];
            var samples = new List<(double[] pattern, double[] target, int cls)>();
            (int dr, int dc)[] shifts = { (0, 0), (1, 0), (-1, 0), (0, 1), (0, -1) };

            for (int cls = 0; cls < classes; cls++)
            {
                basePatterns[cls] = TrainingData.GetPattern(cls);
                baseTargets[cls]  = TrainingData.GetTarget(cls);
                foreach (var (dr, dc) in shifts)
                {
                    var shifted = ShiftPattern(basePatterns[cls], dr, dc);
                    if (shifted != null) samples.Add((shifted, baseTargets[cls], cls));
                }
            }

            // vlastné (používateľom nakreslené) vzory – tiež augmentované posunmi.
            // Pridávame ich viackrát, aby mali pri učení dostatočnú váhu voči 36 šablónam.
            foreach (var (ucls, upattern) in userSamples)
            {
                if (ucls < 0 || ucls >= classes) continue;
                foreach (var (dr, dc) in shifts)
                {
                    var shifted = ShiftPattern(upattern, dr, dc);
                    if (shifted != null)
                    {
                        samples.Add((shifted, baseTargets[ucls], ucls));
                        samples.Add((shifted, baseTargets[ucls], ucls));  // dvojnásobná váha
                    }
                }
            }

            var order = Enumerable.Range(0, samples.Count).ToArray();
            var noisy = new double[inputs];
            double cleanMse = double.MaxValue;
            bool converged = false;
            int epoch;

            for (epoch = 1; epoch <= MaxEpochs; epoch++)
            {
                if (token.IsCancellationRequested)
                    return (null, epoch, cleanMse, false);

                // Fisher–Yatesovo premiešanie poradia vzorov
                for (int i = order.Length - 1; i > 0; i--)
                {
                    int j = rng.Next(i + 1);
                    (order[i], order[j]) = (order[j], order[i]);
                }

                // jedna epocha učenia na augmentovaných vzoroch
                foreach (int idx in order)
                {
                    var (pattern, target, _) = samples[idx];

                    // pre tento vzor náhodne zvolená intenzita šumu a výpadku
                    double flipP = rng.NextDouble() * flipMax;
                    double dropP = rng.NextDouble() * dropMax;

                    for (int i = 0; i < inputs; i++)
                    {
                        double v = pattern[i];
                        if (rng.NextDouble() < flipP) v = 1.0 - v;             // preklopenie pixelu
                        if (v > 0.5 && rng.NextDouble() < dropP) v = 0.0;      // vymazanie aktívneho pixelu
                        noisy[i] = v;
                    }
                    net.TrainSample(noisy, target);
                }

                // --- deterministické vyhodnotenie na čistých základných vzoroch ---
                double mseSum = 0.0;
                bool allCorrect = true;
                for (int cls = 0; cls < classes; cls++)
                {
                    var outp = net.FeedForward(basePatterns[cls]);
                    if (BackpropNetwork.ArgMax(outp) != cls) allCorrect = false;
                    for (int o = 0; o < classes; o++)
                    {
                        double e = baseTargets[cls][o] - outp[o];
                        mseSum += e * e;
                    }
                }
                cleanMse = mseSum / (classes * classes);

                // vlastné vzory sa tiež musia klasifikovať správne, inak by tréning
                // mohol skončiť skôr, než sa nový znak stihol naučiť
                if (allCorrect)
                {
                    foreach (var (ucls, upattern) in userSamples)
                    {
                        if (BackpropNetwork.ArgMax(net.FeedForward(upattern)) != ucls)
                        {
                            allCorrect = false;
                            break;
                        }
                    }
                }

                if (epoch % 5 == 0)
                    progress.Report((epoch, cleanMse));

                if (allCorrect && cleanMse <= TargetMse)
                {
                    converged = true;
                    progress.Report((epoch, cleanMse));
                    break;
                }
            }

            return (net, Math.Min(epoch, MaxEpochs), cleanMse, converged);
        }

        // ---------------------------------------------------- rozpoznávanie
        // Prah istoty, pod ktorým výsledok označíme ako neistý (ale aj tak ho ukážeme).
        private const double ConfidenceThreshold = 0.30;

        private void Recognize()
        {
            if (_network == null) return;

            var raw = ReadGrid();
            if (raw.All(v => v < 0.5))
            {
                _resultLabel.Text = "–";
                _detailLabel.Text = "Mriežka je prázdna.";
                return;
            }

            var outputs = _network.FeedForward(CenterPattern(raw));

            // Normalizovaná istota = podiel výstupu na súčte všetkých výstupov.
            // Toto je zmysluplnejšia miera než surová hodnota sigmoidy či softmax
            // cez 36 tried: víťaz jasne vedie, keď je vzor rozpoznateľný.
            double sum = 0.0;
            for (int i = 0; i < outputs.Length; i++) sum += outputs[i];
            if (sum < 1e-9) sum = 1e-9;

            // indexy troch najsilnejších tried
            int[] top = Enumerable.Range(0, outputs.Length)
                                  .OrderByDescending(i => outputs[i])
                                  .Take(3)
                                  .ToArray();

            int best = top[0];
            double conf = outputs[best] / sum;
            char bestChar = TrainingData.Classes[best];

            // Vždy zobrazíme najlepší odhad (nie holé „?“).
            _resultLabel.Text = bestChar.ToString();

            // Zoznam top-3 kandidátov s ich podielmi.
            string candidates = string.Join("   ",
                top.Where(i => outputs[i] / sum >= 0.02)
                   .Select(i => $"{TrainingData.Classes[i]} {outputs[i] / sum:P0}"));

            _detailLabel.Text = conf >= ConfidenceThreshold
                ? $"Istota {conf:P0}   ·   {candidates}"
                : $"Nízka istota {conf:P0} (odhad)   ·   {candidates}";
        }

        // ---------------------------------------------------- režim učenia
        /// <summary>
        /// Pridá aktuálne nakreslený znak ako vlastný tréningový vzor pre triedu
        /// vybranú v rozbaľovacom zozname, uloží ho na disk a preučí sieť.
        /// </summary>
        private async Task LearnCurrentAsync()
        {
            var raw = ReadGrid();
            if (raw.All(v => v < 0.5))
            {
                _statusLabel.Text = "Najprv nakresli znak, potom klikni na „Naučiť“.";
                return;
            }

            int cls = _cmbPattern.SelectedIndex;
            if (cls < 0) return;

            // uložíme vycentrovaný vzor (rovnako sa centruje aj pri rozpoznávaní)
            _userSamples.Add((cls, CenterPattern(raw)));
            SaveUserSamples();
            UpdateUserInfo();

            char ch = TrainingData.Classes[cls];
            _statusLabel.Text = $"Pridaný vzor pre „{ch}“. Preučujem sieť…";
            ClearGrid();

            await TrainAsync();   // hneď preučí, takže nový vzor sa prejaví
        }

        /// <summary>Zabudne všetky vlastné vzory a preučí sieť len na zabudovaných.</summary>
        private async Task ForgetUserSamplesAsync()
        {
            if (_userSamples.Count == 0) return;

            _userSamples.Clear();
            SaveUserSamples();
            UpdateUserInfo();
            _statusLabel.Text = "Vlastné vzory vymazané. Preučujem sieť…";

            await TrainAsync();
        }

        private void UpdateUserInfo()
        {
            _lblUserInfo.Text = $"Vlastné vzory: {_userSamples.Count}";
            if (_btnForget != null)
                _btnForget.Enabled = _btnForget.Enabled && _userSamples.Count > 0;
        }

        /// <summary>Načíta vlastné vzory z disku (ak súbor existuje).</summary>
        private void LoadUserSamples()
        {
            try
            {
                if (!File.Exists(UserSamplesPath)) return;

                foreach (var line in File.ReadAllLines(UserSamplesPath))
                {
                    var parts = line.Split(':');
                    if (parts.Length != 2) continue;
                    if (!int.TryParse(parts[0], out int cls)) continue;
                    string bits = parts[1].Trim();
                    if (bits.Length != GridSize * GridSize) continue;

                    var pattern = new double[GridSize * GridSize];
                    for (int i = 0; i < pattern.Length; i++)
                        pattern[i] = bits[i] == '1' ? 1.0 : 0.0;
                    _userSamples.Add((cls, pattern));
                }
            }
            catch
            {
                // poškodený súbor ignorujeme – radšej začneme bez vlastných vzorov
            }
        }

        /// <summary>Uloží vlastné vzory na disk (jeden riadok = „trieda:100 bitov“).</summary>
        private void SaveUserSamples()
        {
            try
            {
                string dir = Path.GetDirectoryName(UserSamplesPath)!;
                Directory.CreateDirectory(dir);

                var lines = _userSamples.Select(s =>
                {
                    var sb = new System.Text.StringBuilder(GridSize * GridSize + 4);
                    sb.Append(s.cls).Append(':');
                    foreach (var v in s.pattern) sb.Append(v > 0.5 ? '1' : '0');
                    return sb.ToString();
                });
                File.WriteAllLines(UserSamplesPath, lines);
            }
            catch
            {
                // ak zápis zlyhá (napr. práva), vzory zostanú aspoň v pamäti do zavretia
            }
        }
    }
}
