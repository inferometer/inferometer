package flags

import (
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/inferometer/inferometer/data"
)

var loadCatalog = sync.OnceValues(data.Load)

func parseFor(t *testing.T, engine, cmd string) Launch {
	t.Helper()
	cat, err := loadCatalog()
	if err != nil {
		t.Fatal(err)
	}
	var spec EngineFlagSpec
	if engine != "" {
		e, ok := cat.Engine(engine)
		if !ok {
			t.Fatalf("no engine %q", engine)
		}
		spec = SpecFromEngine(e)
	}
	return ParseLaunch(cmd, spec, cat.Settings)
}

// show renders settings as "key|flag|value|state".
func show(l Launch) string {
	var out []string
	for _, s := range l.Settings {
		out = append(out, strings.Join([]string{s.Key, s.Flag, s.Value, s.State}, "|"))
	}
	return strings.Join(out, " ")
}

func TestParseLaunch(t *testing.T) {
	for _, tc := range []struct {
		name, engine, cmd, want, backend string
		inexact                          bool
	}{
		{name: "llama.cpp", engine: "llamacpp", cmd: `llama-server -m Qwen3-8B-Q4_K_M.gguf -fit on -fa 1 -c 36864 --port 44867 --no-mmap --mlock`,
			want: "auto_fit|-fit|on|on flash_attn|-fa|1|on ctx_size|-c|36864|36864 mmap|--no-mmap||off mlock|--mlock||on"},
		{name: "koboldcpp names its backend", engine: "koboldcpp", cmd: `koboldcpp-nocuda.exe --model M.gguf --port 5 --contextsize 8192 --flashattention --usevulkan --skiplauncher --quiet --jinja`,
			want: "ctx_size|--contextsize|8192|8192 flash_attn|--flashattention||on jinja|--jinja||on", backend: "vulkan"},
		{name: "rustingstrata", engine: "rustingstrata", cmd: `rustingstrata serve --model M.gguf --gpu --arena --device 0,1 --split 70,30 --ctx 262144 --kv q4 --mtp --addr 1.2.3.4:8082 --no-webui --prompt-cache pc --cache-ram 0`,
			want: "use_gpu|--gpu||on arena|--arena||on device|--device|0,1|0,1 tensor_split|--split|70,30|70,30 ctx_size|--ctx|262144|262144 kv_cache_type|--kv|q4|q4 " +
				"draft_max|--mtp||on prompt_cache|--prompt-cache|file|file cache_ram|--cache-ram|0|0"},
		{name: "polystrata", engine: "polystrata", cmd: `strata-poly --serve --model "Some NemoChonk.gguf" --max-context 8192 --no-draft --kv q8_0 --pin-workers 0-5 --ram-experts-mib -1 --expert-profile prof_work.txt`,
			want: "ctx_size|--max-context|8192|8192 spec_decoding|--no-draft||off kv_cache_type|--kv|q8_0|q8_0 pin_workers|--pin-workers|0-5|0-5 " +
				"ram_experts_mib|--ram-experts-mib|-1|-1 expert_profile|--expert-profile|file|file"},
		{name: "docker options are not engine settings", engine: "vllm", cmd: `docker run --rm --init --name box-1 -p 1.2.3.4:80:80 -v models:ro --gpus all -e VLLM_ATTENTION_BACKEND=flashinfer img:tag --model models --host 0.0.0.0 --port 80 --max-model-len 4096 --gpu-memory-utilization 0.60`,
			want: "attention_backend|VLLM_ATTENTION_BACKEND|flashinfer|flashinfer ctx_size|--max-model-len|4096|4096 gpu_memory_utilization|--gpu-memory-utilization|0.60|0.6"},
		{name: "ignored but mapped flags are shown without their value", engine: "llamacpp", cmd: `llama-server -m a.gguf --lora mine.gguf`,
			want: "lora|--lora|file|file"},
		{name: "repeated flag", engine: "llamacpp", cmd: `llama-server -ot exps=CPU -ot "blk\.1\.=CPU" -c 1 -c 2`, want: "override_tensor|-ot|exps=CPU,blk\\.1\\.=CPU|exps=CPU,blk\\.1\\.=CPU ctx_size|-c|2|2"},
		{name: "context in k", engine: "strata", cmd: `strata launch --family f --model compact --context 32k --vision off --access lan --port 1 --set STRATA_Q4_NO_CHUNK=1 --set me=alice`,
			want: "ctx_size|--context|32k|32768 vision|--vision|off|off launcher_override|--set|hidden|hidden"},
		{name: "engine without a manifest", cmd: `basalt serve --model M.basalt --alias me --host 1.2.3.4 --port 1 --max-context 40960 --gpu-mode split`,
			want: "max-context|--max-context|40960|40960 gpu-mode|--gpu-mode|split|split"},
		{name: "template value", engine: "rustingstrata", cmd: `rustingstrata serve --model {model} --ctx {ctx} --addr {host}:{port}`, want: "ctx_size|--ctx|unknown|unknown", inexact: true},
		{name: "stray word", engine: "vllm", cmd: `vllm serve M --max-model-len 4096 (plugin 0.0.5)`, want: "ctx_size|--max-model-len|4096|4096", inexact: true},
		{name: "unknown variable", engine: "llamacpp", cmd: `MY_SWITCH=1 llama-server -c 1`, want: "ctx_size|-c|1|1", inexact: true},
		{name: "empty settings", engine: "ollama", cmd: `ollama serve`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			l := parseFor(t, tc.engine, tc.cmd)
			if got := show(l); got != tc.want || l.Backend != tc.backend || l.Exact == tc.inexact {
				t.Errorf("\n got  %s (backend %q, exact %v)\n want %s (backend %q, exact %v)", got, l.Backend, l.Exact, tc.want, tc.backend, !tc.inexact)
			}
		})
	}
}

// Nothing private from a launch command may appear in the publishable fields, whichever flag carries it.
func TestParseLaunchKeepsPrivateValuesOut(t *testing.T) {
	secrets := []string{"/home/alice/models", `C:\Users\alice\x.gguf`, "sk-abcdefghijklmnopqrstuvwx", "192.168.7.9", "192.168.7.9:8080",
		"alice-desktop.lan", "alice@box", "fe80::1", "hunter2-alice", "GPU-8932f937-d72c-4106-c12f-20bd9faed9f6", "user=alice", "n=2,who=alice"}
	for _, engine := range []string{"llamacpp", "rustingstrata", "polystrata", "strata", "koboldcpp", "ollama", ""} {
		for _, v := range secrets {
			for _, form := range []string{"--mystery '%s'", "--mystery='%s'", "--api-key '%s'", "--hf-token '%s'", "--prompt-cache '%s'", "--model '%s'",
				"--host '%s'", "--device '%s'", "--lora '%s'", "--usage-log '%s'", "-ot '%s'", "'%s'"} {
				cmd := "OLLAMA_MODELS='" + v + "' CUDA_VISIBLE_DEVICES='" + v + "' FOO='" + v + "' server " + fmt.Sprintf(form, v)
				for _, s := range parseFor(t, engine, cmd).Settings {
					for _, pub := range []string{s.Key, s.Flag, s.Value, s.State} {
						if strings.Contains(pub, "alice") || strings.Contains(pub, v) {
							t.Errorf("%s: %q publishes %q", engine, cmd, pub)
						}
					}
				}
			}
		}
	}
}
