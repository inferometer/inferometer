package redact

import (
	"bytes"
	"encoding/json"
	"fmt"
	"regexp"
	"strings"

	"github.com/inferometer/inferometer/schema"
)

// class says how the strings of one document field are treated.
type class uint8

const (
	// classText is the default for every field that is not listed: all text rules.
	classText class = iota
	// classOutput is model output and the fixed inputs that grading compares it with. The server regrades these
	// texts, so pattern rules never touch them; see compiled.output.
	classOutput
	// classToken is an enum value, id, hash, number or timestamp. A value that does not look like one gets the
	// full text rules.
	classToken
	// classFact is a catalog fact (hardware, OS, versions): secrets and paths only.
	classFact
	// classIdentity is a model name or source reference: like classFact plus IP addresses, and a path is one value.
	classIdentity
	// classValue is a single free-form value such as a launch argument: all text rules, and a path runs to the end.
	classValue
	// classRoute is an HTTP route from the signed manifest.
	classRoute
	// classLog is an engine log tail: text whose first word may be the rest of a cut path.
	classLog
)

// fieldClasses lists every field that does not get the full text rules. Arrays add no path segment and "*"
// matches any map key. Being listed here is an exception that needs a reason: a field that can hold free text
// from the machine must stay out. TestEveryStringFieldIsRedacted fails when a schema field keeps private data.
var fieldClasses = map[string]class{
	// Model output and grading inputs.
	"fidelity.oracle.text":                      classOutput,
	"fidelity.oracle.top_logprobs.t":            classOutput,
	"fidelity.canaries.text":                    classOutput,
	"tasks.items.output":                        classOutput,
	"tasks.items.forbidden":                     classOutput,
	"tasks.items.forbidden_hit":                 classOutput,
	"tasks.forbidden_tokens":                    classOutput,
	"long_tasks.tasks.rounds.reply":             classOutput,
	"accuracy.benches.items.answer":             classOutput,
	"accuracy.benches.items.got":                classOutput,
	"accuracy.benches.items.gold":               classOutput,
	"engine_checks.items.reply.text":            classOutput,
	"engine_checks.items.reply.calls.name":      classOutput,
	"engine_checks.items.reply.calls.arguments": classOutput,
	"engine_checks.items.plain.text":            classOutput,
	"engine_checks.items.plain.calls.name":      classOutput,
	"engine_checks.items.plain.calls.arguments": classOutput,
	"pelican.svg":                               classOutput,
	"pelican.prompt":                            classOutput, // validated against the fixed prompt

	// Enums, ids, hashes, timestamps.
	"suite_version": classToken, "session_id": classToken, "mode": classToken, "profile": classToken,
	"started_at": classToken, "cache_buster": classToken,
	"client.version": classToken, "client.os": classToken, "client.arch": classToken, "client.install_id": classToken,
	"client.build_hash": classToken, "client.pubkey": classToken, "client.commit": classToken, "client.go_version": classToken,
	"challenge.id":    classToken,
	"hardware.source": classToken, "hardware.fingerprint": classToken,
	"hardware.gpus.pci_id": classToken, "hardware.gpus.subsys_id": classToken, "hardware.gpus.vendor": classToken,
	"hardware.cpu.isa": classToken, "hardware.ram.type": classToken,
	"microbench.gpu_micro_source": classToken,
	"engine.commit":               classToken, "engine.release_date": classToken, "engine.backend": classToken,
	"engine.backend_source": classToken, "engine.logprob_semantics": classToken,
	"model.evidence.file_fingerprint": classToken, "model.user_confirmed.quantizer_source": classToken,
	"model.evidence.file_sha256": classToken, "model.evidence.ollama_digest": classToken,
	"model.evidence.size.source": classToken,
	"perf.test":                  classToken, "perf.timing_source": classToken, "perf.skipped": classToken, "perf.repeatability": classToken,
	"perf.contamination_check": classToken, "concurrency.skipped": classToken, "concurrency.contamination_check": classToken,
	"concurrency_plan.decision": classToken, "concurrency_plan.reason": classToken,
	"depth_plan.decision": classToken, "depth_plan.reason": classToken,
	"text_speed.kind": classToken, "text_speed.timing_source": classToken, "text_speed.skipped": classToken,
	"text_speed.contamination_check": classToken,
	"engine_checks.id":               classToken, "engine_checks.skipped": classToken,
	"engine_checks.items.reply.error": classToken, "engine_checks.items.plain.error": classToken,
	"scenarios.id": classToken, "scenarios.skipped": classToken, "skips.test": classToken, "skips.reason": classToken,
	"fidelity.oracle.prompt_id": classToken, "fidelity.oracle.mode": classToken, "fidelity.oracle.sha256": classToken,
	"fidelity.canaries.sha256": classToken, "fidelity.reference.pack": classToken, "fidelity.reference.method": classToken,
	"tasks.items.family": classToken, "tasks.items.error_kind": classToken, "tasks.items.answer_channel": classToken,
	"tasks.way": classToken, "tasks.skipped": classToken,
	"long_tasks.way": classToken, "long_tasks.skipped": classToken, "long_tasks.tasks.id": classToken, "long_tasks.tasks.rounds.error": classToken,
	// accuracy.benches.items.error is not listed: it holds transport errors and Python tracebacks, and is not graded.
	"accuracy.suite": classToken, "accuracy.version": classToken, "accuracy.benches.id": classToken,
	"accuracy.benches.skipped": classToken, "accuracy.benches.items.error_kind": classToken,
	"tasks.template_checks.structure": classToken, "pelican.finish_reason": classToken, "failure.class": classToken,
	"provenance.engine_profile.id": classToken, "provenance.engine_profile.sha256": classToken,
	"provenance.manifest.sha256": classToken, "provenance.manifest.key_id": classToken, "provenance.manifest.suite_version": classToken,
	"provenance.manifest.engine.id": classToken, "provenance.manifest.engine.install_kind": classToken,
	"provenance.manifest.engine.channel": classToken, "provenance.manifest.engine.resolved_commit": classToken,
	"provenance.manifest.engine.checksum_source": classToken, "provenance.manifest.engine.assets.sha256": classToken,

	// Catalog facts and versions. A host named "bazzite" must not erase the OS name.
	"hardware.cpu.vendor": classFact, "hardware.cpu.model": classFact, "hardware.gpus.name": classFact,
	"hardware.gpus.driver": classFact, "hardware.gpus.compute": classFact, "hardware.runtimes.*": classFact,
	"hardware.os.name": classFact, "hardware.os.version": classFact, "hardware.os.kernel": classFact,
	"microbench.tool": classFact, "engine.name": classFact, "engine.version": classFact, "engine.detected_by": classFact,
	"engine.wrapper_chain.name": classFact, "engine.wrapper_chain.version": classFact, "engine.runtimes.*": classFact,
	"engine.source_branch": classFact, "engine.source_tag": classFact, "engine.source_ref": classFact,
	"model.evidence.gguf.architecture": classFact, "model.evidence.gguf.size_label": classFact, "model.evidence.gguf.file_type": classFact,
	"model.quant_detail.format": classFact, "model.quant_detail.tier": classFact, "model.quant_detail.geometry": classFact,
	"model.quant_detail.kv": classFact, "model.quant_detail.spec": classFact, "model.quant_detail.source": classFact,
	"model.quant_detail.experts.format": classFact, "model.quant_detail.experts.precision": classFact,
	"model.quant_detail.trunk.format": classFact, "model.quant_detail.trunk.precision": classFact,
	"model.quant_detail.ple.format": classFact, "model.quant_detail.ple.precision": classFact,
	"model.quant_detail.mtp.format": classFact, "model.quant_detail.mtp.precision": classFact,
	"provenance.manifest.engine.pin": classFact, "provenance.manifest.engine.resolved_tag": classFact,
	"provenance.manifest.engine.resolved_version": classFact, "provenance.manifest.engine.assets.name": classFact,

	"accuracy.benches.items.name": classFact, // fixed item names such as HumanEval/32

	// Names of public things, which may equal a login name.
	"model.evidence.served_ids": classIdentity, "model.evidence.file_name": classIdentity, "model.evidence.hf_repo": classIdentity,
	"model.evidence.lmstudio_quant": classIdentity, "model.evidence.gguf.name": classIdentity, "model.evidence.gguf.basename": classIdentity,
	"model.user_confirmed.base_model": classIdentity, "model.user_confirmed.quant": classIdentity,
	"model.user_confirmed.format": classIdentity, "model.user_confirmed.quantizer": classIdentity,
	"engine.source_url": classIdentity, "provenance.manifest.engine.launch_template": classIdentity,

	// Single values from the user's command line.
	"provenance.launch_argv": classValue, "engine.flags.**": classValue, "engine.flags_extra.**": classValue,
	"model.evidence.raw.**": classValue,

	"provenance.manifest.engine.ready_path": classRoute,
	"failure.log_tail":                      classLog,
}

var (
	// Base64 may start with "/", so the public key needs "/" here; a path never has this shape and length.
	tokenShapeRe = regexp.MustCompile(`^(?:[A-Za-z0-9_.:+@=-]{0,128}|[A-Za-z0-9+/]{43}=)$`)
	routeShapeRe = regexp.MustCompile(`^/?[a-z0-9_.-]+(?:/[a-z0-9_.-]+){0,4}/?$`)
)

// maxFieldDepth is the number of segments of the longest path in fieldClasses. Below that depth a field can only belong
// to a "**" subtree, so walk stops recording the path there: a document may nest thousands of levels.
var maxFieldDepth = func() int {
	n := 0
	for p := range fieldClasses {
		n = max(n, strings.Count(p, ".")+1)
	}
	return n
}()

// classOf looks path up, then its "*" (one map key) and "**" (whole subtree) forms.
func classOf(path []string) class {
	if len(path) <= maxFieldDepth {
		if c, ok := fieldClasses[strings.Join(path, ".")]; ok {
			return c
		}
	}
	for i := min(len(path)-1, maxFieldDepth); i > 0; i-- {
		pre := strings.Join(path[:i], ".")
		if i == len(path)-1 {
			if c, ok := fieldClasses[pre+".*"]; ok {
				return c
			}
		}
		if c, ok := fieldClasses[pre+".**"]; ok {
			return c
		}
	}
	return classText
}

// maxScan bounds the bytes of one document that go through the pattern rules. A real run has a few tens of
// kilobytes outside model output; an upload may hold 16 MiB, and the server redacts on every read. Text over the
// limit is removed, never passed through.
const maxScan = 1 << 20

func (c *compiled) field(s string, k class) string {
	s = strings.ReplaceAll(s, "\x00", "\uFFFD") // no database holds a NUL; a damaged engine may write one
	if k == classOutput {
		return c.output(s)
	}
	if c.scanned += len(s); c.scanned > maxScan {
		return Marker
	}
	switch k {
	case classToken:
		if tokenShapeRe.MatchString(s) {
			// Only the credential formats and address ranges that cannot be part of an id.
			for _, x := range c.exact {
				s = strings.ReplaceAll(s, x, Marker)
			}
			return redactIPs(tokenRe.ReplaceAllString(s, "${1}"+Marker), false)
		}
	case classFact:
		return c.text(s, fact)
	case classIdentity:
		return c.text(s, identity)
	case classValue:
		return c.text(s, full|rWhole)
	case classRoute:
		if routeShapeRe.MatchString(s) && !homeSegRe.MatchString(s) {
			return s
		}
	case classLog:
		return c.text(cutPath(s), full)
	}
	return c.text(s, full)
}

// cutPath reduces the first word of a log tail when it is the end of a path whose start was cut off
// ("ice/models/x.gguf: no such file"), which no path rule can recognise.
func cutPath(s string) string {
	end := strings.IndexAny(s, " \t\r\n\"'")
	if end < 0 {
		end = len(s)
	}
	w := s[:end]
	if strings.Contains(w, "://") || strings.HasPrefix(w, "/") || strings.HasPrefix(w, `\\`) || driveRe.MatchString(w) {
		return s
	}
	if strings.Count(w, "/") >= 2 || strings.Contains(w, `\`) {
		return w[strings.LastIndexAny(w, `/\`)+1:] + s[end:]
	}
	return s
}

// openMap reports a subtree whose keys come from the machine instead of the schema.
func openMap(path []string) bool {
	k := classOf(append(append([]string(nil), path...), "\x00"))
	return k == classValue
}

func (c *compiled) walk(v any, path []string, n *int) any {
	switch t := v.(type) {
	case string:
		out := c.field(t, classOf(path))
		if out != t {
			*n++
		}
		return out
	case []any:
		flag, nth := "", 0 // the flag before, and how many of its values have been seen
		for i, x := range t {
			s, isString := x.(string)
			if !isString {
				flag = ""
				t[i] = c.walk(x, path, n)
				continue
			}
			// ["--api-key", "VALUE"]: the value is its own element. ["--api-key=VALUE"]: it runs to the end of the element.
			out, done := s, false
			if flag != "" {
				out, done = argValue(flag, s, nth)
				nth++
			}
			if !done {
				flag, nth = "", 0
				if name, v, ok := strings.Cut(s, "="); strings.HasPrefix(s, "-") && !ok {
					flag = s
				} else if ok && strings.HasPrefix(s, "-") {
					if v, done = argValue(name, v, 0); done {
						out = name + "=" + v
					}
				}
			}
			if !done {
				t[i] = c.walk(x, path, n)
				continue
			}
			if out != s {
				*n++
			}
			t[i] = out
		}
		return t
	case map[string]any:
		open := openMap(path)
		keys := make([]string, 0, len(t))
		for k := range t {
			keys = append(keys, k)
		}
		for _, k := range keys {
			x := t[k]
			sub := path
			if len(path) <= maxFieldDepth+1 {
				sub = append(path[:len(path):len(path)], k)
			}
			nv, nk := any(nil), k
			switch s, isString := x.(string); {
			case open && secretFlag(k) && x != nil && (!isString || !openValue(s)) && !isBool(x),
				open && isString && promptName(k) && !openPrompt(s):
				nv = Marker
				*n++
			case open && isString && hostKey(k) && !keepHost(s):
				nv = replaceHostValue(s)
				if nv != s {
					*n++
				}
			case open && hostKey(k) && isStrings(x):
				for i, h := range x.([]any) {
					if out := replaceHostValue(h.(string)); out != h {
						x.([]any)[i] = out
						*n++
					}
				}
				nv = x
			default:
				nv = c.walk(x, sub, n)
			}
			if open {
				if nk = c.field(k, classValue); nk != k {
					*n++
					delete(t, k)
				}
			}
			t[nk] = nv
		}
		return t
	}
	return v
}

// Flags redacts a stored engine.flags map in place and returns it.
func Flags(m map[string]any) map[string]any {
	n := 0
	Options{}.compile().walk(m, []string{"engine", "flags"}, &n)
	return m
}

// Argv returns a redacted copy of a launch argument list. The value of a secret flag may be its own element.
func Argv(argv []string) []string {
	if len(argv) == 0 {
		return nil
	}
	list := make([]any, len(argv))
	for i, a := range argv {
		list[i] = a
	}
	n := 0
	Options{}.compile().walk(list, []string{"provenance", "launch_argv"}, &n)
	out := make([]string, len(argv))
	for i, a := range list {
		out[i] = a.(string)
	}
	return out
}

// argValue treats s as value number nth of a command-line flag. done=false: s is not a value that needs this, so the
// ordinary rules apply to it.
func argValue(flag, s string, nth int) (out string, done bool) {
	next := strings.HasPrefix(s, "-") // the next flag, or a value like "-x9"
	switch {
	case strings.ContainsAny(flag, " \t"):
		return s, false // a command line in one element
	case s == Marker:
		return s, secretFlag(flag) || promptName(flag)
	case secretFlag(flag):
		if openValue(s) || strings.HasPrefix(s, "--") || next && nth > 0 {
			return s, false
		}
		// Some flags take a list: keys (vLLM), or model, sizes, key and worker name (KoboldCpp).
		list := strings.Contains(flag, "key") && extraKeyRe.MatchString(" "+s) || strings.HasSuffix(strings.ToLower(flag), "hordeconfig")
		return Marker, nth == 0 || list
	case promptName(flag):
		if nth == 0 && !openPrompt(s) && (!next || strings.Contains(s, " ")) {
			return Marker, true
		}
	case hostKey(flag):
		if nth == 0 && !next && !strings.Contains(s, "/") {
			return replaceHostValue(s), true
		}
	}
	return s, false
}

func isStrings(v any) bool {
	l, ok := v.([]any)
	for _, x := range l {
		if _, isString := x.(string); !isString {
			return false
		}
	}
	return ok
}

func isBool(v any) bool { _, ok := v.(bool); return ok }

func hostKey(k string) bool {
	w := words(k)
	if len(w) == 0 {
		return false
	}
	switch w[len(w)-1] {
	case "host", "hosts", "hostname", "addr", "address", "bind", "listen", "rpc", "peer", "peers", "user", "username", "login", "hordeworkername":
		return true
	case "server", "servers":
		return len(w) > 1 && w[len(w)-2] == "rpc"
	}
	return false
}

// replaceHostValue removes a host name but keeps a loopback address with its port.
func replaceHostValue(s string) string {
	if strings.Contains(s, ",") {
		parts := strings.Split(s, ",")
		for i, p := range parts {
			parts[i] = replaceHostValue(strings.TrimSpace(p))
		}
		return strings.Join(parts, ",")
	}
	h, port := s, ""
	if i := strings.LastIndexByte(s, ':'); i >= 0 && strings.Count(s, ":") == 1 {
		h, port = s[:i], s[i:]
	}
	if h == "" || h == Marker || keepHost(h) {
		return s
	}
	return Marker + port
}

// Value redacts one decoded run document (the result of json.Unmarshal into any) in place and returns it with
// the number of changed strings.
func (o Options) Value(doc any) (any, int) {
	n := 0
	return o.compile().walk(doc, nil, &n), n
}

// JSON redacts one encoded run document. Numbers and unknown fields are kept.
func (o Options) JSON(raw []byte) ([]byte, int, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var doc any
	if err := dec.Decode(&doc); err != nil {
		return nil, 0, fmt.Errorf("decoding run: %w", err)
	}
	doc, n := o.Value(doc)
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(doc); err != nil {
		return nil, 0, fmt.Errorf("encoding run: %w", err)
	}
	return bytes.TrimRight(buf.Bytes(), "\n"), n, nil
}

// Run returns a redacted copy of run and the number of changed strings. The input is not changed.
func (o Options) Run(run *schema.Run) (*schema.Run, int, error) {
	raw, err := json.Marshal(run)
	if err != nil {
		return nil, 0, fmt.Errorf("encoding run: %w", err)
	}
	raw, n, err := o.JSON(raw)
	if err != nil {
		return nil, 0, err
	}
	var out schema.Run
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, 0, fmt.Errorf("re-decoding redacted run: %w", err)
	}
	repair(&out)
	return &out, n, nil
}

// repair keeps the document valid: a marker can be longer than the text it replaced, and a source URL on a
// private host is not a URL any more. A run must not be rejected for that.
func repair(r *schema.Run) {
	if strings.Contains(r.Engine.SourceURL, Marker) {
		r.Engine.SourceURL = ""
	}
	if f := r.Fidelity; f != nil {
		for i := range f.Oracle {
			f.Oracle[i].Text = schema.CapUTF8(f.Oracle[i].Text, schema.MaxOutputBytes)
		}
		for i := range f.Canaries {
			f.Canaries[i].Text = schema.CapUTF8(f.Canaries[i].Text, schema.MaxOutputBytes)
		}
	}
	if t := r.Tasks; t != nil {
		for i := range t.Items {
			t.Items[i].Output = schema.CapUTF8(t.Items[i].Output, schema.MaxOutputBytes)
		}
	}
	if l := r.LongTasks; l != nil {
		for i := range l.Tasks {
			for j := range l.Tasks[i].Rounds {
				rd, cut := &l.Tasks[i].Rounds[j], false
				rd.Reply, cut = schema.CapLongReply(rd.Reply)
				rd.Clipped = rd.Clipped || cut
			}
		}
	}
	for i := range r.EngineChecks {
		for j := range r.EngineChecks[i].Items {
			it := &r.EngineChecks[i].Items[j]
			it.Reply.Cap()
			if it.Plain != nil {
				it.Plain.Cap()
			}
		}
	}
	if a := r.Accuracy; a != nil {
		for i := range a.Benches {
			for j := range a.Benches[i].Items {
				it := &a.Benches[i].Items[j]
				it.Answer = schema.CapUTF8(it.Answer, schema.MaxOutputBytes)
				it.Got, it.Gold = schema.CapUTF8(it.Got, 512), schema.CapUTF8(it.Gold, 512)
				it.Error = schema.CapUTF8(it.Error, 1024)
			}
		}
	}
	if p := r.Pelican; p != nil && p.SVGBytes > 0 {
		p.SVGBytes = len(p.SVG)
	}
	if f := r.Failure; f != nil && len(f.LogTail) > schema.MaxLogTail {
		f.LogTail = strings.ToValidUTF8(f.LogTail[len(f.LogTail)-schema.MaxLogTail:], "")
	}
	if p := r.Provenance; p != nil {
		for i := range p.LaunchArgv {
			p.LaunchArgv[i] = schema.CapUTF8(p.LaunchArgv[i], schema.MaxLaunchArgvLen)
		}
	}
}
