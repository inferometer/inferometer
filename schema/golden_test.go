package schema

import (
	"encoding/json"
	"flag"
	"os"
	"time"
)

var update = flag.Bool("update", false, "rewrite testdata/run_v1.json and run.schema.json")

func fp(x float64) *float64 { return &x }
func ip(x int) *int         { return &x }
func sp(x string) *string   { return &x }
func bp(x bool) *bool       { return &x }

func goldStat(m float64) *Stat {
	return &Stat{Median: m, Min: m * 0.98, Max: m * 1.02, Stdev: m * 0.01, N: 3}
}

func goldPerf(test string, depth, pt, gt int, pp, tg float64) PerfResult {
	p := PerfResult{Test: test, Depth: depth, PromptTokens: pt, GenTokens: gt, Concurrency: 1, TimingSource: "native", Reps: []Rep{}}
	for k := 0; k < 3; k++ {
		r := Rep{PromptTokens: pt, GenTokens: gt, TTFTms: 180, E2Ems: 2900, ITLp50ms: 8.1, ITLp99ms: 12.4}
		if pp > 0 {
			r.PPClient, r.PPNative = pp*0.97, fp(pp)
			r.TTFTms = float64(pt) / pp * 1000
		}
		if tg > 0 {
			r.TGClient, r.TGNative = tg*0.98, fp(tg)
		}
		p.Reps = append(p.Reps, r)
	}
	if pp > 0 {
		p.PP = goldStat(pp)
		p.TTFTms = goldStat(float64(pt) / pp * 1000)
	}
	if tg > 0 {
		p.TG = goldStat(tg)
		p.TTFTms = goldStat(180)
		p.ITLp50ms, p.ITLp99ms = fp(8.1), fp(12.4)
	}
	return p
}

// goldenRun builds the golden document in Go; testdata/run_v1.json is its encoding.
func goldenRun() *Run {
	return &Run{
		SchemaVersion: 1, SuiteVersion: "1.0",
		Client: ClientInfo{Version: "0.3.1", OS: "linux", Arch: "amd64", InstallID: "7d0c1a52-3f0e-4c2b-9a77-5b1f0f6f3c11"},
		Mode:   ModeRun, Profile: ProfileStandard,
		StartedAt: time.Date(2026, 11, 27, 12, 0, 0, 0, time.UTC), DurationS: 912.4, Complete: true,
		Hardware: Hardware{
			Fingerprint: "sha256:5f2c9a1be0d34c7788a1d0c9f4e2b6a37c1d9e8f0a4b5c6d7e8f9a0b1c2d3e4f",
			CPU:         CPU{Vendor: "AMD", Model: "AMD Ryzen 7 5800X", Cores: 8, Threads: 16, BaseMHz: 3800, BoostMHz: 4700, L3MB: 32, ISA: []string{"avx2", "fma", "f16c"}},
			RAM:         RAM{TotalGB: 64, Type: "DDR4", SpeedMTs: 3600, Channels: 2, DIMMs: 2},
			GPUs: []GPU{{Index: 0, Vendor: "nvidia", Name: "NVIDIA GeForce RTX 2070 SUPER", PCIID: "10de:1e84", SubsysID: "1458:4040",
				VRAMGB: 8, Driver: "565.57.01", Compute: "7.5", PCIe: &PCIeLink{GenCur: 3, WidthCur: 16, GenMax: 3, WidthMax: 16}, PowerLimitW: 215}},
			OS:                OSInfo{Name: "Ubuntu", Version: "24.04", Kernel: "6.8.0-149-generic"},
			Runtimes:          map[string]string{"cuda": "12.6", "vulkan": "1.3.290"},
			Laptop:            bp(false),
			DetectionWarnings: []string{},
		},
		Microbench: &Microbench{RAMReadGBs: fp(44.8), RAMWriteGBs: fp(31.2), RAMCopyGBs: fp(38.5), RAMLatencyNs: fp(68.3), VRAMReadGBs: fp(412.0),
			VRAMCopyGBs: fp(398.5), H2DGBs: fp(12.1), D2HGBs: fp(12.6), FP16TFLOPS: fp(34.9), Tool: "ibgpu 0.1 vulkan", GPUMicroSource: "ibgpu"},
		Engine: EngineInfo{Name: "llama.cpp", Version: "b7012", Commit: "abc1234", ReleaseDate: "2026-11-20", Backend: "cuda", WrapperChain: []WrapperLink{},
			DetectedBy: "process", NCtx: 32768, Slots: 4, GPULayersFrac: fp(1),
			LaunchCmdRaw: "llama-server -m Qwen3.6-35B-A3B-Q4_K_M.gguf -ngl 99 -ncmoe 30 -fa on -c 32768 -np 4",
			Flags:        map[string]any{"gpu_layers": 99, "n_cpu_moe": 30, "flash_attn": true, "ctx": 32768, "parallel": 4},
			FlagsExtra:   map[string]any{}, SpecDecoding: false, LogprobSemantics: "raw"},
		Model: ModelInfo{
			Evidence: ModelEvidence{ServedIDs: []string{"Qwen3.6-35B-A3B-Q4_K_M.gguf"}, FileName: "Qwen3.6-35B-A3B-Q4_K_M.gguf",
				FileSHA256: "9b1d5f0e7c3a2d4b6e8f0a1c3d5e7f9b0a2c4e6f8b0d2f4a6c8e0b2d4f6a8c0e",
				GGUF: &GGUFInfo{Architecture: "qwen3moe", Basename: "Qwen3.6", SizeLabel: "35B-A3B", FileType: "Q4_K_M",
					WeightBytes: 21400000000, ParamsTotal: 35000000000, ParamsActive: 3300000000, ExpertsTotal: ip(128), ExpertsActive: ip(8),
					ContextLength: 262144, BlockCount: 48, TensorTypes: map[string]int64{"q4_K": 17200000000, "q6_K": 3900000000, "f32": 300000000}}},
			UserConfirmed: &ModelIdentity{BaseModel: "qwen3.6-35b-a3b", Quant: "Q4_K_M", Format: "gguf", Quantizer: "unsloth"},
		},
		Perf: []PerfResult{
			goldPerf("pp512", 0, 512, 1, 1450.2, 0), goldPerf("pp2048", 0, 2048, 1, 1610.7, 0), goldPerf("tg128", 0, 32, 128, 0, 48.6),
			goldPerf("pp512@d4096", 4096, 4608, 1, 1320.5, 0), goldPerf("tg128@d4096", 4096, 4096, 128, 0, 44.1),
			goldPerf("pp512@d16384", 16384, 16896, 1, 980.3, 0), goldPerf("tg128@d16384", 16384, 16384, 128, 0, 35.2),
			func() PerfResult {
				p := goldPerf("tg128@d65536", 65536, 65536, 128, 0, 0)
				p.Reps, p.TimingSource, p.Skipped = []Rep{}, "client", sp("ctx")
				return p
			}(),
		},
		Concurrency: []ConcurrencyResult{
			{C: 1, AggTG: 48.6, StreamTGP50: 48.6, TTFTP50ms: 420, TTFTP99ms: 450},
			{C: 2, AggTG: 71.3, StreamTGP50: 36.0, TTFTP50ms: 640, TTFTP99ms: 810},
			{C: 4, AggTG: 98.9, StreamTGP50: 25.1, TTFTP50ms: 1100, TTFTP99ms: 1620},
			{C: 8, Skipped: sp("slots")},
		},
		Scenarios: []ScenarioResult{
			{ID: "chat_multiturn", Metrics: map[string]float64{"tg": 47.9}, Series: map[string][]float64{"ttft_ms_by_turn": {410, 95, 99, 104, 101, 108}}},
			{ID: "json_constrained", Metrics: map[string]float64{}, Skipped: sp("unsupported")},
		},
		Fidelity: &Fidelity{
			Oracle: []OracleOutput{
				{PromptID: "o01", Mode: "raw", Text: " the quick brown fox jumps over the lazy dog.", SHA256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", CompletionTokens: 10,
					TopLogprobs: [][]TokenLogprob{{{T: " the", LP: -0.01}, {T: " a", LP: -4.8}}, {{T: " quick", LP: -0.2}, {T: " lazy", LP: -2.9}}}},
				{PromptID: "o02", Mode: "chat", Text: "Paris.", SHA256: "a1b2c3d4e5f60718293a4b5c6d7e8f90112233445566778899aabbccddeeff00", CompletionTokens: 3},
			},
			SelfMatchRate: fp(1.0),
			Reference:     &ReferenceKLD{Pack: "qwen3.6-35b-a3b@1", KLDMean: 0.031, KLDP99: 0.41, Top1Agree: 0.962, RefInTop5: 0.995, PositionsScored: 768, Coverage: 0.98, Method: "stepwise"},
		},
		Tasks: &Tasks{
			Items:   []TaskItem{{Family: "trace", Index: 3, Difficulty: 2, Output: "Final answer: 42", ClientCorrect: true}, {Family: "strings", Index: 1, Difficulty: 1, Output: "Final answer: olleh", ClientCorrect: true}},
			Summary: map[string]TaskSummary{"trace": {N: 12, Correct: 10}, "strings": {N: 12, Correct: 11}},
		},
		TelemetrySummary: &TelemetrySummary{SampleHz: 2, Phases: map[string]PhaseTelemetry{
			"P3": {DurationS: 420, GPUUtilAvg: []float64{71.4}, GPUUtilP95: []float64{93}, VRAMPeakGB: []float64{7.6}, PowerAvgW: []float64{161}, TempAvgC: []float64{68.2}, TempMaxC: []float64{74.5}, CPUUtilAvg: 38.5, RAMPeakGB: 24.2, RAMAvgGB: 21.4, EnergyJ: fp(67620), JPerToken: fp(3.31)},
		}},
		Skips: []Skip{{Test: "tg128@d65536", Reason: "ctx"}, {Test: "c8", Reason: "slots"}},
	}
}

func writeGolden() error {
	out, err := json.MarshalIndent(goldenRun(), "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile("testdata/run_v1.json", append(out, '\n'), 0o644)
}
