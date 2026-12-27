package data

import (
	"errors"
	"fmt"
	"regexp"
	"strings"
)

var (
	slugRE  = regexp.MustCompile(`^[a-z0-9]+(-[a-z0-9.]+)*$`)
	pciIDRE = regexp.MustCompile(`^[0-9a-f]{4}:[0-9a-f]{4}$`)

	gpuVendors    = set("nvidia", "amd", "intel", "apple")
	cpuVendors    = set("amd", "intel", "apple")
	memTypes      = set("GDDR5", "GDDR5X", "GDDR6", "GDDR6X", "GDDR7", "HBM2", "HBM2e", "HBM3", "HBM3e", "LPDDR4X", "LPDDR5", "LPDDR5X", "DDR5", "DDR4")
	backendsSet   = set("cuda", "rocm", "vulkan", "metal", "sycl", "cpu", "opencl", "musa", "cann")
	formatsSet    = set("gguf", "safetensors", "exl2", "exl3", "mlx", "llamafile", "basalt", "ninfer", "strata")
	valueTypes    = set("bool", "int", "float", "string", "path")
	settingGroups = set("compute", "context", "memory", "caching", "drafting", "output")
	aliasKinds    = set("gpu", "cpu", "engine", "model", "quant")
	quantClass    = set("fp16", "bf16", "fp8", "q8", "6bit", "5bit", "4bit", "3bit", "le2bit")
)

func set(v ...string) map[string]bool {
	m := make(map[string]bool, len(v))
	for _, s := range v {
		m[s] = true
	}
	return m
}

func equalFold(a, b string) bool { return strings.EqualFold(a, b) }

// Validate checks required fields, unique slugs/ids and known enum values.
func (c *Catalog) Validate() error {
	var errs []error
	add := func(f string, a ...any) { errs = append(errs, fmt.Errorf(f, a...)) }

	slugs, pcis := map[string]bool{}, map[string]string{}
	for i, g := range c.GPUs {
		w := fmt.Sprintf("gpu[%d] %q", i, g.Name)
		if g.Name == "" || g.Slug == "" || g.Arch == "" || g.Generation == "" || g.ReleaseYear == 0 {
			add("%s: missing required field", w)
		}
		if !slugRE.MatchString(g.Slug) {
			add("%s: bad slug %q", w, g.Slug)
		}
		if slugs[g.Slug] {
			add("%s: duplicate slug", w)
		}
		slugs[g.Slug] = true
		if !gpuVendors[g.Vendor] {
			add("%s: unknown vendor %q", w, g.Vendor)
		}
		if !memTypes[g.MemType] {
			add("%s: unknown mem_type %q", w, g.MemType)
		}
		if g.SpecMemBWGBs <= 0 || g.SpecFP16TFLOP <= 0 || g.MemBusBits <= 0 {
			add("%s: spec numbers must be > 0", w)
		}
		if g.VRAMGB == nil && !g.IsApple && !g.IsIGPU {
			add("%s: vram_gb required for discrete GPUs", w)
		}
		if l := g.PCIeLanesMax; l != 0 && (l != 4 && l != 8 && l != 16 || g.PCIeGenMax == 0 || g.IsApple || g.IsIGPU) {
			add("%s: pcie_lanes_max %d needs a discrete card with pcie_gen_max, and must be 4, 8 or 16", w, l)
		}
		if g.IsApple != (g.Vendor == "apple") {
			add("%s: is_apple inconsistent with vendor", w)
		}
		for _, p := range g.PCIIDs {
			if !pciIDRE.MatchString(p) {
				add("%s: bad pci id %q", w, p)
			}
			if o, ok := pcis[p]; ok {
				add("%s: pci id %s already used by %s", w, p, o)
			}
			pcis[p] = g.Slug
		}
	}

	for i, g := range c.GPUs {
		for _, p := range g.SharedPCIIDs {
			if o := pcis[p]; o == "" || o == g.Slug {
				add("gpu[%d] %q: shared pci id %s must be in pci_ids of another card", i, g.Name, p)
			}
		}
	}

	cslugs := map[string]bool{}
	for i, p := range c.CPUs {
		w := fmt.Sprintf("cpu[%d] %q", i, p.Name)
		if p.Name == "" || p.Slug == "" || p.Arch == "" || p.Cores <= 0 || p.Threads < p.Cores || p.ReleaseYear == 0 || len(p.ISA) == 0 {
			add("%s: missing/invalid required field", w)
		}
		if !slugRE.MatchString(p.Slug) {
			add("%s: bad slug %q", w, p.Slug)
		}
		if cslugs[p.Slug] {
			add("%s: duplicate slug", w)
		}
		cslugs[p.Slug] = true
		if !cpuVendors[p.Vendor] {
			add("%s: unknown vendor %q", w, p.Vendor)
		}
	}

	eids := map[string]bool{}
	for _, e := range c.Engines {
		eids[e.ID] = true
	}
	seenE := map[string]bool{}
	for _, e := range c.Engines {
		w := "engine " + e.ID
		if e.ID == "" || e.Engine == "" || e.Name == "" || e.RepoURL == "" || len(e.Backends) == 0 || len(e.Formats) == 0 {
			add("%s: missing required field", w)
		}
		if seenE[e.ID] {
			add("%s: duplicate id", w)
		}
		seenE[e.ID] = true
		switch e.Relation {
		case "", "fork", "wrapper":
		default:
			add("%s: relation must be fork or wrapper, got %q", w, e.Relation)
		}
		if e.CoreEngine != "" && e.Relation == "" {
			add("%s: core_engine set without relation (fork|wrapper)", w)
		}
		if e.CoreEngine != "" && !eids[e.CoreEngine] {
			add("%s: unknown core_engine %q", w, e.CoreEngine)
		}
		for _, b := range e.Backends {
			if !backendsSet[b] {
				add("%s: unknown backend %q", w, b)
			}
		}
		for _, f := range e.Formats {
			if !formatsSet[f] {
				add("%s: unknown format %q", w, f)
			}
		}
		if e.Install != nil {
			add("%s: install must be null for now", w)
		}
		if d := e.Drafting; d.Default != "off" && d.Default != "depends" || d.Source == "" {
			add("%s: drafting needs default off or depends, and a source", w)
		}
		for _, set := range e.Drafting.OffWhen {
			for _, k := range set {
				if _, ok := e.ValueTypes[k]; !ok {
					add("%s: drafting off_when key %q has no value type", w, k)
				}
			}
		}
		if e.API != nil {
			for _, m := range validateAPI(e.API) {
				add("%s: api: %s", w, m)
			}
		}
		keys := map[string]bool{}
		for raw, k := range e.FlagMap {
			if !strings.HasPrefix(raw, "-") || k == "" {
				add("%s: bad flag_map entry %q -> %q", w, raw, k)
			}
			keys[k] = true
		}
		for raw, k := range e.Negations {
			if !strings.HasPrefix(raw, "-") {
				add("%s: bad negation %q", w, raw)
			}
			keys[k] = true
			if e.ValueTypes[k] != "bool" {
				add("%s: negation target %q must be bool", w, k)
			}
		}
		for raw, kv := range e.Fixed {
			if !strings.HasPrefix(raw, "-") || !strings.Contains(kv, "=") {
				add("%s: bad fixed entry %q -> %q", w, raw, kv)
			}
		}
		for k, t := range e.ValueTypes {
			if !valueTypes[t] {
				add("%s: unknown value type %q for %q", w, t, k)
			}
		}
		for k := range keys {
			if _, ok := e.ValueTypes[k]; !ok {
				add("%s: no value_types entry for canonical key %q", w, k)
			}
		}
		for _, k := range e.Repeatable {
			if !keys[k] {
				add("%s: repeatable key %q has no flag", w, k)
			}
		}
		for _, kv := range e.Fixed {
			k, _, _ := strings.Cut(kv, "=")
			keys[k] = true
		}
		for _, k := range e.EnvMap {
			keys[k] = true
		}
		for k := range keys {
			if _, ok := c.Settings.ByKey[k]; !ok {
				add("%s: canonical key %q has no entry in settings.yaml", w, k)
			}
		}
		for env, k := range e.EnvMap {
			if _, ok := e.ValueTypes[k]; !ok && k != "kv_cache_type" {
				add("%s: env %s maps to key %q without value type", w, env, k)
			}
		}
	}

	for k, v := range c.Settings.ByKey {
		if v.Label == "" || !settingGroups[v.Group] {
			add("setting %q: needs a label and a known group, got %q/%q", k, v.Label, v.Group)
		}
	}
	for _, f := range c.Settings.IgnoreFlags {
		if f == "" || strings.HasPrefix(f, "-") {
			add("settings: ignore flag %q must be written without dashes", f)
		}
	}

	for _, x := range c.Settings.PublicWords {
		if x == "" || x != strings.ToLower(x) || strings.ContainsAny(x, " _-.,:=") {
			add("settings: public word %q must be one lower-case word", x)
		}
	}

	mids, mslugs := map[string]bool{}, map[string]bool{}
	for i, m := range c.Models {
		w := fmt.Sprintf("model[%d] %q", i, m.ID)
		if m.ID == "" || m.Slug == "" || m.Name == "" || m.Family == "" {
			add("%s: missing required field", w)
		}
		if mids[m.ID] || mslugs[m.Slug] {
			add("%s: duplicate id/slug", w)
		}
		mids[m.ID], mslugs[m.Slug] = true, true
		if m.IsMoE && m.ParamsActive != nil && m.ParamsTotal != nil && *m.ParamsActive >= *m.ParamsTotal {
			add("%s: active params must be < total for MoE", w)
		}
		if !m.IsMoE && (m.ExpertsTotal != nil || m.ExpertsActive != nil) {
			add("%s: experts set on non-MoE", w)
		}
		if m.HFDownloads != nil && *m.HFDownloads < 0 {
			add("%s: hf_downloads must be >= 0", w)
		}
	}

	q := c.Quants
	qc := set(q.Classes...)
	for k := range quantClass {
		if !qc[k] {
			add("quant_classes: missing class %q", k)
		}
	}
	seenQ := map[string]bool{}
	for _, e := range q.Entries {
		k := e.Format + "/" + strings.ToLower(e.Quant)
		if seenQ[k] {
			add("quant %s: duplicate", k)
		}
		seenQ[k] = true
		if !formatsSet[e.Format] && e.Format != "gptq" && e.Format != "awq" {
			add("quant %s: unknown format", k)
		}
		if !quantClass[e.Class] || e.BPW <= 0 {
			add("quant %s: bad class/bpw", k)
		}
	}
	for _, r := range q.BPWClasses {
		if !quantClass[r.Class] || r.Max <= r.Min {
			add("bpw_class %v invalid", r)
		}
	}

	seenA := map[string]bool{}
	for i, a := range c.Aliases {
		w := fmt.Sprintf("alias[%d] %q", i, a.Text)
		if !aliasKinds[a.Kind] || a.Text == "" || a.Canonical == "" {
			add("%s: invalid", w)
			continue
		}
		k := a.Kind + "/" + strings.ToLower(a.Text)
		if seenA[k] {
			add("%s: duplicate", w)
		}
		seenA[k] = true
		ok := false
		switch a.Kind {
		case "gpu":
			ok = slugs[a.Canonical]
		case "cpu":
			ok = cslugs[a.Canonical]
		case "engine":
			ok = eids[a.Canonical]
		case "model":
			ok = mslugs[a.Canonical]
		case "quant":
			ok = true
		}
		if !ok {
			add("%s: unknown canonical %q", w, a.Canonical)
		}
	}
	return errors.Join(errs...)
}

// validateAPI checks a declarative profile: enums, regexes, source references, templates.
func validateAPI(a *API) []string {
	var errs []string
	bad := func(f string, args ...any) { errs = append(errs, fmt.Sprintf(f, args...)) }
	re := func(where, expr string) {
		if expr == "" {
			return
		}
		if _, err := regexp.Compile(expr); err != nil {
			bad("%s: bad regex %q", where, expr)
		}
	}
	conds := func(where string, cs []APICond) {
		for _, c := range cs {
			re(where, c.Regex)
		}
	}
	switch a.Detect.Combine {
	case "", "max", "sum":
	default:
		bad("detect.combine %q", a.Detect.Combine)
	}
	if a.Detect.Cap < 0 || a.Detect.Cap > 100 {
		bad("detect.cap out of range")
	}
	if len(a.Detect.Rules) == 0 {
		bad("detect.rules is empty")
	}
	for i, r := range a.Detect.Rules {
		if !strings.HasPrefix(r.Get, "/") {
			bad("detect.rules[%d].get must start with /", i)
		}
		if r.Score < 0 || r.Score > 100 || (!r.Deny && r.Score == 0) {
			bad("detect.rules[%d].score %d", i, r.Score)
		}
		conds(fmt.Sprintf("detect.rules[%d]", i), r.When)
	}
	switch a.Timings.Format {
	case "", "none", "llama_cpp_timings", "lmstudio_stats", "koboldcpp_perf":
	default:
		bad("timings.format %q", a.Timings.Format)
	}
	if a.Timings.Format == "koboldcpp_perf" && a.Timings.Endpoint == "" {
		bad("timings.endpoint required for koboldcpp_perf")
	}
	switch a.LogprobSemantics {
	case "", "raw", "post_sampling", "unknown":
	default:
		bad("logprob_semantics %q", a.LogprobSemantics)
	}
	switch a.CacheControl {
	case "", "toggle", "salt", "launch", "none":
	default:
		bad("cache_control %q", a.CacheControl)
	}
	if a.CacheControl == "launch" && len(a.CacheDisableArgs) == 0 {
		bad("cache_control launch needs cache_disable_args")
	}
	if a.CacheControl != "launch" && len(a.CacheDisableArgs) > 0 {
		bad("cache_disable_args only apply to cache_control launch")
	}
	switch a.CacheBuster {
	case "", "nonce":
	default:
		bad("cache_buster %q (want nonce or empty)", a.CacheBuster)
	}
	for _, arg := range a.RequiredLaunchArgs {
		if !strings.HasPrefix(arg, "-") {
			bad("required_launch_args entry %q must start with '-'", arg)
		}
	}
	if l := a.Load; l != nil {
		switch l.Format {
		case "prometheus", "llamacpp":
		default:
			bad("load.format %q", l.Format)
		}
	}
	switch a.Knobs.ThinkingAlwaysOn {
	case "", "possible", "yes":
	default:
		bad("knobs.thinking_always_on %q", a.Knobs.ThinkingAlwaysOn)
	}
	src := map[string]bool{"runtime": a.Runtime != nil}
	for i, s := range a.Probe.Sources {
		if s.Name == "" || !strings.HasPrefix(s.Get, "/") || src[s.Name] {
			bad("probe.sources[%d] needs unique name and get path", i)
		}
		src[s.Name] = true
		if s.Select != nil {
			conds("probe.sources.select", s.Select.Skip)
			conds("probe.sources.select", s.Select.Prefer)
		}
	}
	ex := func(name string, cs []APIExtract) {
		for _, c := range cs {
			if c.From != "" && !src[c.From] {
				bad("probe.fields.%s: unknown source %q", name, c.From)
			}
			if c.From == "" && c.Value == "" {
				bad("probe.fields.%s: candidate needs from or value", name)
			}
			re("probe.fields."+name, c.Regex)
			for _, m := range c.Map {
				re("probe.fields."+name, m.Match)
			}
		}
	}
	f := a.Probe.Fields
	for n, cs := range map[string][]APIExtract{"engine_name": f.EngineName, "version": f.Version, "commit": f.Commit, "backend": f.Backend,
		"n_ctx": f.NCtx, "slots": f.Slots, "spec_decoding": f.SpecDecoding, "model_file": f.ModelFile, "hf_repo": f.HFRepo,
		"model_ref": f.ModelRef, "served_ids": f.ServedIDs, "lmstudio_quant": f.LMStudioQuant, "gguf_arch": f.GGUFArch,
		"gguf_file_type": f.GGUFFileType, "gguf_context_length": f.GGUFContextLength} {
		ex(n, cs)
	}
	for n, cs := range f.Raw {
		ex("raw."+n, cs)
	}
	for _, rc := range f.RawCopy {
		if !src[rc.From] {
			bad("probe.fields.raw_copy: unknown source %q", rc.From)
		}
	}
	if r := a.Probe.RequestIf; r != nil {
		if !src[r.Source] {
			bad("probe.request_if: unknown source %q", r.Source)
		}
		conds("probe.request_if", r.When)
	}
	for _, w := range a.WrapperChain {
		if w.FromRuntime && a.Runtime == nil {
			bad("wrapper_chain from_runtime needs runtime")
		}
		if !w.FromRuntime && w.Name == "" {
			bad("wrapper_chain entry needs name or from_runtime")
		}
	}
	if t := a.Endpoints.Tokenize; t != nil && (!strings.HasPrefix(t.Path, "/") || len(t.CountPaths) == 0) {
		bad("endpoints.tokenize needs path and count_paths")
	}
	if a.Endpoints.ChatPrefix != "" && !strings.HasPrefix(a.Endpoints.ChatPrefix, "/") {
		bad("endpoints.chat_prefix must start with /")
	}
	if p := a.Endpoints.ApplyTemplate; p != "" && (!strings.HasPrefix(p, "/") || !a.Endpoints.RawCompletions) {
		bad("endpoints.apply_template must start with / and needs raw_completions")
	}
	return errs
}
