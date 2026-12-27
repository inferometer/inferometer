package redact

import (
	"encoding/json"
	"os"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/inferometer/inferometer/schema"
)

func TestString(t *testing.T) {
	const m = Marker
	for _, c := range []struct{ name, in, want string }{
		// Paths keep their base name.
		{"unix", "open /home/alice/models/x.gguf: no such file", "open x.gguf: no such file"},
		{"unix home", "open /home/alice: denied", "open " + m + ": denied"},
		{"key colon", "path:/home/alice/x.gguf", "path:x.gguf"},
		{"key equals", "--model=/srv/models/x.gguf", "--model=x.gguf"},
		{"path list", "PATH=/home/alice/bin:/usr/local/bin", "PATH=bin:bin"},
		{"pipe", "a|/home/alice/x|b", "a|x|b"},
		{"windows", `load C:\Users\alice\models\x.gguf failed`, "load x.gguf failed"},
		{"windows slash", "load C:/Users/alice/models/x.gguf failed", "load x.gguf failed"},
		{"windows key", `MODELS:C:\Users\alice\AppData`, "MODELS:AppData"},
		{"windows home", `C:\Users\alice: denied`, m + ": denied"},
		{"windows space", `open C:\Users\John Doe\models\x.gguf now`, "open x.gguf now"},
		{"windows escaped", `"C:\\Users\\alice\\x.gguf"`, `"x.gguf"`},
		{"unc", `\\nas\share\models\x.gguf`, "x.gguf"},
		{"wsl unc", `\\wsl$\Ubuntu\home\alice\x.gguf`, "x.gguf"},
		{"unc share", `see \\nas\alice`, "see " + m},
		{"quoted space", `-m "/home/alice/My Models/x.gguf" -c 1`, `-m "x.gguf" -c 1`},
		{"quoted command", `bash -c "/opt/bin/llama-server -m /home/alice/x.gguf"`, `bash -c "llama-server -m x.gguf"`},
		{"unquoted space in user", "open /home/john doe/x.gguf now", "open x.gguf now"},
		{"shell escaped space", `cat /home/john\ doe/x.gguf`, "cat x.gguf"},
		{"file url", "file:///home/alice/x.gguf", "x.gguf"},
		{"file url windows", "file:///C:/Users/alice/x.gguf", "x.gguf"},
		{"tilde", "~/models/x.gguf", "x.gguf"},
		{"inside word", "-I=foo,home/alice/x", "-I=foo,home/" + m + "/x"},
		{"hub snapshot", "/root/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/0123456789abcdef0123456789abcdef01234567", "Qwen/Qwen3-8B"},

		// Secrets.
		{"flag space", "srv --api-key hunter2 -c 4096", "srv --api-key " + m + " -c 4096"},
		{"flag equals", "srv --api-key=hunter2 -c 4096", "srv --api-key=" + m + " -c 4096"},
		{"flag quoted", `srv --api-key "hunter 2" -c 1`, `srv --api-key "` + m + `" -c 1`},
		{"flag list", "vllm --api-key first1234 second5678 --port 1", "vllm --api-key " + m + " " + m + " --port 1"},
		{"two flags", "srv --api-key abc12345 --hf-token hunter2 -c 1", "srv --api-key " + m + " --hf-token " + m + " -c 1"},
		{"flag json", `["--api-key", "hunter2", "-c"]`, `["--api-key", "` + m + `", "-c"]`},
		{"flag short", "srv -hft abc123 -c 1", "srv -hft " + m + " -c 1"},
		{"flag underscore", "srv --hf_token abc123", "srv --hf_token " + m},
		{"flag single dash", "srv -api-key abc123", "srv -api-key " + m},
		{"env", "HF_TOKEN=hf_abc123 OPENAI_API_KEY='x y' run", "HF_TOKEN=" + m + " OPENAI_API_KEY='" + m + "' run"},
		{"json", `{"api_key": "hunter2", "n": 1}`, `{"api_key": "` + m + `", "n": 1}`},
		{"json escaped", `{\"apiKey\":\"hunter2\"}`, `{\"apiKey\":\"` + m + `\"}`},
		{"header", "Authorization: Bearer abc.def", "Authorization: Bearer " + m},
		{"header basic", "authorization: Basic YWxpY2U6cHc=", "authorization: Basic " + m},
		{"header key", "x-api-key: hunter2", "x-api-key: " + m},
		{"url credentials", "https://alice:pw@example.com/x", "https://" + m + "@example.com/x"},
		{"url query", "https://example.com/x?token=hunter2&a=1", "https://example.com/x?token=" + m + "&a=1"},
		{"sk", "key sk-test-123 used", "key " + m + " used"},
		{"hf", "x hf_abcdefghijklmnopqrst", "x " + m},
		{"ghp", "x ghp_abcdefghijklmnopqrst", "x " + m},
		{"github_pat", "x github_pat_abcdefghijklmnopqrst_1", "x " + m},

		// Addresses.
		{"public", "API rate limit exceeded for 203.0.113.7. (But", "API rate limit exceeded for " + m + ". (But"},
		{"port", "dial 203.0.113.7:443", "dial " + m + ":443"},
		{"private", "--addr 192.168.1.5:80 10.1.2.3 172.20.0.2", "--addr " + m + ":80 " + m + " " + m},
		{"tailscale", "http://100.64.1.2:8082/v1", "http://" + m + ":8082/v1"},
		{"ipv6", "dial [2001:db8::7]:443 and fe80::1%eth0 via 2001:db8::9", "dial [" + m + "]:443 and " + m + " via " + m},
		{"mac", "nic 00:00:5e:00:53:01 up", "nic " + m + " up"},

		// Names.
		{"user at host", "alice@workstation:~$", m + ":~$"},
		{"kv", "user=alice host: box1", "user=" + m + " host: " + m},
		{"host flag", "--host mybox --port 1", "--host " + m + " --port 1"},
		{"mdns", "reach box.lan failed", "reach " + m + " failed"},
		{"url host", "http://mybox:8080/v1", "http://" + m + ":8080/v1"},
		{"windows host", `DESKTOP-AB12CD3\alice`, m},
		{"user at address", "ssh bob@10.0.0.4", "ssh " + m},

		// Secret words at the end of a longer name.
		{"glued password", "koboldcpp --adminpassword hunter2 --port 1", "koboldcpp --adminpassword " + m + " --port 1"},
		{"glued key", "koboldcpp --hordekey=hunter2 --port 1", "koboldcpp --hordekey=" + m + " --port 1"},
		{"glued token", "tgi --ngrokauthtoken hunter2", "tgi --ngrokauthtoken " + m},
		{"key flag", "srv --key hunter2 -c 1", "srv --key " + m + " -c 1"},
		{"key flag equals", "srv --key=hunter2", "srv --key=" + m},
		{"pass flag", "srv --pass hunter2 --admin-pass hunter3", "srv --pass " + m + " --admin-pass " + m},
		{"horde config", "koboldcpp --hordeconfig MyModel 512 2048 hunter2 alicespc --port 1", "koboldcpp --hordeconfig " + m + " --port 1"},
		{"password in a sentence", "login with password hunter2x failed", "login with password " + m + " failed"},
		{"url key", "http://example.com/x?a=1&key=hunter2&b=2", "http://example.com/x?a=1&key=" + m + "&b=2"},
		{"url signature", "http://example.com/x?sig=hunter2", "http://example.com/x?sig=" + m},
		{"url amazon", "https://example.com/x?X-Amz-Credential=AKx&X-Amz-Signature=ff", "https://example.com/x?X-Amz-Credential=" + m + "&X-Amz-Signature=" + m},
		{"key with quote", `srv --api-key "a\"b" -c 1`, `srv --api-key "` + m + `" -c 1`},

		// Every host of a list.
		{"host list", "srv --rpc 10.0.0.5:50052,mybox:50052 -c 1", "srv --rpc " + m + ":50052," + m + ":50052 -c 1"},
		{"host list keeps loopback", "srv --rpc localhost:50052,box-b:50052", "srv --rpc localhost:50052," + m + ":50052"},
		{"longer host flag", "srv --dist-init-addr mybox:5000", "srv --dist-init-addr " + m + ":5000"},

		// Text the user wrote for the model.
		{"prompt", `cli -p "my private text" -n 5`, `cli -p "` + m + `" -n 5`},
		{"prompt without quotes", "srv --system-prompt You are Bob's helper at 5 Elm St --port 1", "srv --system-prompt " + m + " --port 1"},
		{"prompt equals", `srv "--system-prompt=You are Bob" -c 1`, `srv "--system-prompt=` + m + `" -c 1`},
		{"prompt with quotes in it", `srv --system-prompt "say \"hi Bob\" now" -c 1`, `srv --system-prompt "` + m + `" -c 1`},
	} {
		t.Run(c.name, func(t *testing.T) {
			got := String(c.in)
			if got != c.want {
				t.Errorf("String(%q)\n got %q\nwant %q", c.in, got, c.want)
			}
			if again := String(got); again != got {
				t.Errorf("not idempotent: %q -> %q", got, again)
			}
		})
	}
}

// Text that must survive unchanged.
func TestStringKeeps(t *testing.T) {
	for _, s := range []string{
		"CUDA error: out of memory (2 GiB requested, 1.5 GiB free)",
		"polystrata 0.1.74.1 and v0.2.20.6",
		"kernel 6.18.33.2-microsoft-standard-WSL2",
		"driver 32.0.21025.1024, koboldcpp-1.125.1.2.zip, rocm 10.2.0",
		"--host 0.0.0.0 --port 8080", "--host 127.0.0.1 --port 8080", "http://127.0.0.1:8080/v1/models", "http://localhost:8080/health", "[::1]:80 [::]:80",
		"unsloth/Qwen3-8B-GGUF:Q4_K_M", "hf.co/unsloth/Qwen3-8B-GGUF:Q4", "GET /v1/models: status 404", "GET /props", "POST /tokenize 500",
		"https://github.com/ggml-org/llama.cpp/releases/tag/b1", "std::vector a::b", "at 12:34:56", "pci 0000:0a:00.0",
		"pp512@d4096: 5 reps", "--max-tokens 128 --eos-token </s> --tokenizer x", "n_tokens = 5, eos_token_id: 7, special_eos_token=2",
		"7 / 2 and 7 // 2", "</s> <</SYS>>", "http://{host}:{port}", "srv --api-key {key}", "llama-server: error while loading shared libraries",
		"llama-bench -p 512 -n 128", "docker run -p 8080:80 img", "srv --prompt-cache --no-display-prompt -c 1", "--hotkey f1 --cache-key model --max-token 5 --maxtoken 5",
		"key: general.name", "3 tests pass: ok", "password required", "https://example.com/x?a=1&page=2&max_tokens=5", "monkey=1 signal=2 compass=3", "--rpc 127.0.0.1:50052",
		"--num-keys many --sort-key size", "detoken=5us subtoken=7",
		"NUMA node: 0", "vllm-openai@sha256:0123456789abcdef", "key general.name: missing",
	} {
		if got := String(s); got != s {
			t.Errorf("changed:\n in  %q\n out %q", s, got)
		}
	}
}

func TestExcerptAndClip(t *testing.T) {
	if got := Excerpt("prefix /home/alice/secret.txt "+strings.Repeat("x", 100)+" tail", 20); strings.Contains(got, "alice") || !strings.HasSuffix(got, " tail") || len([]rune(got)) != 21 {
		t.Errorf("Excerpt = %q", got)
	}
	if got := Clip("hello world", 5); got != "hello…" {
		t.Errorf("Clip = %q", got)
	}
}

func golden(t *testing.T) *schema.Run {
	t.Helper()
	f, err := os.Open("../testdata/run_v1.json")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	run, err := schema.DecodeAndValidate(f)
	if err != nil {
		t.Fatal(err)
	}
	return run
}

// Model output is graded again by the server, so only exact known values may change in it.
func TestOutputIsNotRewritten(t *testing.T) {
	run := golden(t)
	const answer = "7 // 2 = 3, the square root of /home/bob is max(3,4); open C:\\x\\y 10.0.0.1 Final answer: alice"
	run.Tasks = &schema.Tasks{Items: []schema.TaskItem{{Family: "logic_grid", Output: answer, Forbidden: []string{"</s>"}}}, Summary: map[string]schema.TaskSummary{}}
	run.Fidelity = &schema.Fidelity{Oracle: []schema.OracleOutput{{PromptID: "p", Mode: "raw", Text: answer}}, Canaries: []schema.CanaryOutput{{Text: answer}}}
	o := Options{Username: "alice", Hostname: "max", HomeDir: "/home/alice", Secrets: []string{"sk-test-123"}}
	out, _, err := o.Run(run)
	if err != nil {
		t.Fatal(err)
	}
	for _, got := range []string{out.Tasks.Items[0].Output, out.Fidelity.Oracle[0].Text, out.Fidelity.Canaries[0].Text} {
		if got != answer {
			t.Errorf("model output changed: %q", got)
		}
	}
	run.Tasks.Items[0].Output = "see /home/alice/x with sk-test-123 on box-17.example"
	o.Hostname = "box-17.example"
	if out, _, err = o.Run(run); err != nil {
		t.Fatal(err)
	}
	if got, want := out.Tasks.Items[0].Output, "see ~/x with "+Marker+" on "+Marker; got != want {
		t.Errorf("known values: got %q, want %q", got, want)
	}
}

func TestSplitArgvAndFlagMaps(t *testing.T) {
	run := golden(t)
	run.Provenance = &schema.Provenance{LaunchArgv: []string{"srv", "--api-key", "hunter2", "-m", "/home/bob smith/x.gguf", "--model=/home/bob smith/y.gguf", "-c", "4096"}}
	run.Engine.Flags = map[string]any{"api_key": "hunter2", "ctx": 4096, "host": "mybox", "bind": "127.0.0.1:80", "model_file": "/srv/m/x.gguf"}
	out, _, err := Options{}.Run(run)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"srv", "--api-key", Marker, "-m", "x.gguf", "--model=y.gguf", "-c", "4096"}; !reflect.DeepEqual(out.Provenance.LaunchArgv, want) {
		t.Errorf("argv = %q", out.Provenance.LaunchArgv)
	}
	if want := map[string]any{"api_key": Marker, "ctx": 4096.0, "host": Marker, "bind": "127.0.0.1:80", "model_file": "x.gguf"}; !reflect.DeepEqual(out.Engine.Flags, want) {
		t.Errorf("flags = %v", out.Engine.Flags)
	}
	run.Provenance.LaunchArgv = []string{"srv", "--host", "mybox", "--rpc", "mybox:50052,127.0.0.1:50053", "--api-key", "first1234", "second5678", "--hordeconfig", "m", "512", "hunter2", "pc",
		"--system-prompt", "You are Bob", "--system-prompt=You are Bob", "--key=hunter2", "-p", "512", "--user", "bob", "--addr", "http://mybox:80", "--jinja", "--alias", "qwen"}
	run.Engine.Flags = map[string]any{"rpc": []any{"mybox:50052"}, "key": "hunter2", "adminpassword": "hunter2", "system_prompt": "You are Bob", "prompt_cache": "on", "verbose_prompt": true}
	if out, _, err = (Options{}).Run(run); err != nil {
		t.Fatal(err)
	}
	const mk = Marker
	if want := []string{"srv", "--host", mk, "--rpc", mk + ":50052,127.0.0.1:50053", "--api-key", mk, mk, "--hordeconfig", mk, mk, mk, mk,
		"--system-prompt", mk, "--system-prompt=" + mk, "--key=" + mk, "-p", "512", "--user", mk, "--addr", "http://" + mk + ":80", "--jinja", "--alias", "qwen"}; !reflect.DeepEqual(out.Provenance.LaunchArgv, want) {
		t.Errorf("argv = %q\nwant   %q", out.Provenance.LaunchArgv, want)
	}
	if want := map[string]any{"rpc": []any{mk + ":50052"}, "key": mk, "adminpassword": mk, "system_prompt": mk, "prompt_cache": "on", "verbose_prompt": true}; !reflect.DeepEqual(out.Engine.Flags, want) {
		t.Errorf("flags = %v", out.Engine.Flags)
	}
	if again, n, _ := (Options{}).Run(out); n != 0 {
		t.Errorf("not idempotent: %d changes, argv %q", n, again.Provenance.LaunchArgv)
	}
}

func TestSecretFlagsExtra(t *testing.T) {
	run := golden(t)
	run.Engine.FlagsExtra = map[string]any{"token": 12345, "/home/alice/x": true, "nested": map[string]any{"password": "pw"}}
	out, _, err := Options{}.Run(run)
	if err != nil {
		t.Fatal(err)
	}
	if want := map[string]any{"token": Marker, "x": true, "nested": map[string]any{"password": Marker}}; !reflect.DeepEqual(out.Engine.FlagsExtra, want) {
		t.Errorf("flags_extra = %v", out.Engine.FlagsExtra)
	}
}

func TestOversizedTextIsRemovedNotPassedThrough(t *testing.T) {
	big := strings.Repeat("open /home/alice/x ", maxScan/19+1)
	v, _ := Options{}.Value(map[string]any{"a": []any{big, "/home/alice/y"}, "tasks": map[string]any{"items": map[string]any{"output": big}}})
	m := v.(map[string]any)
	for _, x := range m["a"].([]any) {
		if x != Marker {
			t.Errorf("text over the scan limit was kept: %.40q", x)
		}
	}
	if m["tasks"].(map[string]any)["items"].(map[string]any)["output"] != big {
		t.Error("model output does not count against the limit")
	}
}

// outputFields is the complete list of fields that may keep pattern-shaped private data, because they hold model
// output or fixed grading inputs. Adding a field here is a privacy decision.
var outputFields = map[string]bool{
	"fidelity.oracle.text": true, "fidelity.oracle.top_logprobs.t": true, "fidelity.canaries.text": true,
	"tasks.items.output": true, "tasks.items.forbidden": true, "tasks.items.forbidden_hit": true, "tasks.forbidden_tokens": true,
	"long_tasks.tasks.rounds.reply": true,
	"accuracy.benches.items.answer": true, "accuracy.benches.items.got": true, "accuracy.benches.items.gold": true,
	"engine_checks.items.reply.text": true, "engine_checks.items.reply.calls.name": true, "engine_checks.items.reply.calls.arguments": true,
	"engine_checks.items.plain.text": true, "engine_checks.items.plain.calls.name": true, "engine_checks.items.plain.calls.arguments": true,
	"pelican.svg": true, "pelican.prompt": true,
}

// TestEveryStringFieldIsRedacted fills every string of the schema, found by reflection, with private data. A new
// field is covered without touching this test, and fails it only when someone lists the field as an exception.
func TestEveryStringFieldIsRedacted(t *testing.T) {
	const poison = `x /home/alice/m/f.gguf C:\Users\alice\f.gguf --api-key hunter2 hf_abcdefghijklmnopqrst http://192.168.1.5:80/ 100.64.1.2`
	leaks := []string{"alice", "hunter2", "hf_abc", "192.168.1.5", "100.64.1.2"}
	var run schema.Run
	paths := map[string]bool{}
	fill(reflect.ValueOf(&run).Elem(), nil, poison, paths)
	if len(paths) < 100 {
		t.Fatalf("only %d string fields found; the reflection walk is broken", len(paths))
	}
	raw, err := json.Marshal(&run)
	if err != nil {
		t.Fatal(err)
	}
	out, _, err := Options{}.JSON(raw)
	if err != nil {
		t.Fatal(err)
	}
	var doc any
	if err := json.Unmarshal(out, &doc); err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	var check func(v any, path []string)
	check = func(v any, path []string) {
		switch x := v.(type) {
		case map[string]any:
			for k, y := range x {
				check(y, append(path[:len(path):len(path)], k))
			}
		case []any:
			for _, y := range x {
				check(y, path)
			}
		case string:
			p := strings.Join(path, ".")
			seen[p] = true
			if outputFields[p] {
				if x != poison {
					t.Errorf("%s: model output was rewritten", p)
				}
				return
			}
			for _, l := range leaks {
				if strings.Contains(x, l) {
					t.Errorf("%s keeps %q: %s", p, l, x)
				}
			}
		}
	}
	check(doc, nil)
	for p := range paths {
		if !seen[p] {
			t.Errorf("%s was filled but is not in the document", p)
		}
	}
	for p := range outputFields {
		if !seen[p] {
			t.Errorf("%s is listed as model output but is not a schema field", p)
		}
	}
	// Every exception must name a real field, so that a renamed field cannot leave a stale rule behind.
	for p := range fieldClasses {
		base := strings.TrimSuffix(strings.TrimSuffix(p, ".**"), ".*")
		ok := seen[p] || base != p && seen[base+".k"]
		if !ok {
			t.Errorf("fieldClasses lists %q, which is not a string field of the schema", p)
		}
	}
	if v, ok := (Options{}).Value(map[string]any{"new_section": map[string]any{"new_field": poison}}); ok == 0 || strings.Contains(v.(map[string]any)["new_section"].(map[string]any)["new_field"].(string), "alice") {
		t.Error("an unknown field is not redacted by default")
	}
}

func fill(v reflect.Value, path []string, s string, paths map[string]bool) {
	switch v.Kind() {
	case reflect.String:
		v.SetString(s)
		paths[strings.Join(path, ".")] = true
	case reflect.Pointer:
		v.Set(reflect.New(v.Type().Elem()))
		fill(v.Elem(), path, s, paths)
	case reflect.Slice:
		v.Set(reflect.MakeSlice(v.Type(), 1, 1))
		fill(v.Index(0), path, s, paths)
	case reflect.Interface:
		v.Set(reflect.ValueOf(s))
		paths[strings.Join(path, ".")] = true
	case reflect.Map:
		v.Set(reflect.MakeMap(v.Type()))
		e := reflect.New(v.Type().Elem()).Elem()
		fill(e, append(path[:len(path):len(path)], "k"), s, paths)
		v.SetMapIndex(reflect.ValueOf("k").Convert(v.Type().Key()), e)
	case reflect.Struct:
		if v.Type() == reflect.TypeOf(time.Time{}) {
			return
		}
		for i := 0; i < v.NumField(); i++ {
			f := v.Type().Field(i)
			name, _, _ := strings.Cut(f.Tag.Get("json"), ",")
			if !f.IsExported() || name == "-" {
				continue
			}
			sub := path
			if name != "" {
				sub = append(path[:len(path):len(path)], name)
			} else if !f.Anonymous {
				sub = append(path[:len(path):len(path)], f.Name)
			}
			fill(v.Field(i), sub, s, paths)
		}
	}
}

// The server grades the text that Run returns. A reply must come back whole and unchanged, also with text that looks like a path, a
// name or an address.
func TestRepliesSurviveRedaction(t *testing.T) {
	o := Options{Username: "alice", Hostname: "rowing", HomeDir: "/home/alice"}
	run := &schema.Run{SuiteVersion: "2.0", Tasks: &schema.Tasks{Way: schema.WayChat, ForbiddenTokens: []string{"<|im_end|>"}}, LongTasks: &schema.LongTasks{Way: schema.WayChat}}
	for i, s := range []string{"The answer is alice.", "/etc/x/y", "10.0.0.1"} {
		run.Tasks.Items = append(run.Tasks.Items, schema.TaskItem{Family: "pick", Index: i, Output: s, ClientCorrect: true})
	}
	run.Tasks.Items = append(run.Tasks.Items, schema.TaskItem{Family: "pick", Index: 9, Errored: true, ErrorKind: "http"})
	run.LongTasks.Tasks = []schema.LongTask{{ID: schema.LongCheaper, Rounds: []schema.LongRound{
		{Reply: strings.Repeat("a = a // 2, then \\frac{x}{y} for alice at 10.0.0.1\n", 300), Cut: true},
		{Reply: strings.Repeat("x", schema.MaxLongReplyBytes-4) + "\nend"},
		{Error: schema.CheckErrTimeout},
	}}}
	run.Tasks.OpenedWith = "<think>\n\n</think>\n\n"
	run.Model.Evidence.FileFingerprint = "gguf1:" + strings.Repeat("0a", 32)
	out, _, err := o.Run(run)
	if err != nil {
		t.Fatal(err)
	}
	if out.Tasks.OpenedWith != run.Tasks.OpenedWith || out.Model.Evidence.FileFingerprint != run.Model.Evidence.FileFingerprint {
		t.Errorf("changed: %q, %q", out.Tasks.OpenedWith, out.Model.Evidence.FileFingerprint)
	}
	if !reflect.DeepEqual(out.Tasks.Items, run.Tasks.Items) {
		t.Errorf("quick answers changed: %+v", out.Tasks.Items)
	}
	if !reflect.DeepEqual(out.LongTasks, run.LongTasks) {
		t.Error("long replies changed")
	}

	// A removed secret can lengthen a reply past its cap. The end is kept.
	run.LongTasks.Tasks[0].Rounds = []schema.LongRound{{Reply: strings.Repeat("k3y! ", schema.MaxLongReplyBytes/5-4) + "the end"}}
	out, _, err = Options{Secrets: []string{"k3y!"}}.Run(run)
	if err != nil {
		t.Fatal(err)
	}
	rd := out.LongTasks.Tasks[0].Rounds[0]
	if !rd.Clipped || len(rd.Reply) > schema.MaxLongReplyBytes || !strings.HasSuffix(rd.Reply, "the end") || strings.Contains(rd.Reply, "k3y!") {
		t.Errorf("clipped=%v, %d bytes", rd.Clipped, len(rd.Reply))
	}
}

// P8 answers are evidence; the error text is not graded and may name the engine address or a local Python path.
func TestAccuracyErrorIsRedacted(t *testing.T) {
	run := &schema.Run{Accuracy: &schema.Accuracy{Suite: "qbench", Version: "1.1", Benches: []schema.AccuracyBench{{ID: "humaneval", Items: []schema.AccuracyItem{{
		Name: "HumanEval/32", Answer: "return a // b", Error: `Post "http://192.168.1.5:8080/v1": File "/home/alice/py/x.py"`,
	}}}}}}
	out, _, err := Options{}.Run(run)
	if err != nil {
		t.Fatal(err)
	}
	it := out.Accuracy.Benches[0].Items[0]
	if it.Answer != "return a // b" || it.Name != "HumanEval/32" || strings.Contains(it.Error, "192.168") || strings.Contains(it.Error, "alice") {
		t.Errorf("%+v", it)
	}
}

// A damaged engine may write a NUL, which no database holds. Its run can still be uploaded.
func TestNULIsReplaced(t *testing.T) {
	run := &schema.Run{SuiteVersion: "2.0", LongTasks: &schema.LongTasks{Way: schema.WayChat, Tasks: []schema.LongTask{{ID: schema.LongFaults, Rounds: []schema.LongRound{{Reply: "a\x00b"}}}}}}
	out, _, err := Options{}.Run(run)
	if err != nil {
		t.Fatal(err)
	}
	if got := out.LongTasks.Tasks[0].Rounds[0].Reply; got != "a\uFFFDb" {
		t.Errorf("%q", got)
	}
}
