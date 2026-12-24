package main

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/inferometer/inferometer/client/internal/gguf"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/data"
	"github.com/inferometer/inferometer/schema"
)

// contextSetting names what sets the context size of an engine, from the catalog's flag map: a flag
// ("--ctx-size"), else an environment variable ("OLLAMA_CONTEXT_LENGTH"). "" = the catalog does not know.
func contextSetting(engine string) (name string, env bool) {
	cat, err := data.Load()
	if err != nil {
		return "", false
	}
	id := strings.ReplaceAll(strings.ToLower(engine), ".", "")
	for _, e := range cat.Engines {
		if e.ID != id && !strings.EqualFold(e.Engine, engine) && !strings.EqualFold(e.Name, engine) {
			continue
		}
		var fl []string
		for f, key := range e.FlagMap {
			if key == "ctx_size" {
				fl = append(fl, f)
			}
		}
		if len(fl) > 0 { // the long spelling reads best
			sort.Slice(fl, func(i, j int) bool {
				if len(fl[i]) != len(fl[j]) {
					return len(fl[i]) > len(fl[j])
				}
				return fl[i] < fl[j]
			})
			return fl[0], false
		}
		for v, key := range e.EnvMap {
			if key == "ctx_size" {
				return v, true
			}
		}
	}
	return "", false
}

// contextHintFor returns the advice printed when the server's context keeps a run from deeper levels. launched is
// the context in the launch flags (0 = unknown): when it is the total over slots, as llama.cpp's -c is with an
// explicit -np, the advice is a total too.
func contextHintFor(engine string, launched int) func(nctx, slots, want int) string {
	return func(nctx, slots, want int) string {
		name, env := contextSetting(engine)
		if name == "" {
			return ""
		}
		note := ""
		if slots > 1 && launched > 0 && launched/slots == nctx {
			want *= slots
			note = fmt.Sprintf(", shared by %d slots", slots)
		}
		if env {
			return fmt.Sprintf("restart it with %s=%d%s", name, want, note)
		}
		return fmt.Sprintf("restart it with %s %d%s", name, want, note)
	}
}

// intFlag reads an integer launch flag; 0 when absent.
func intFlag(m map[string]any, key string) int {
	n, err := strconv.Atoi(fmt.Sprint(m[key]))
	if err != nil || n < 0 {
		return 0
	}
	return n
}

var shardRe = regexp.MustCompile(`-\d{5}-of-(\d{5})\.gguf$`)

// modelWeightBytes is the size of a GGUF model over all its shards; 0 when a shard is missing.
func modelWeightBytes(path string) int64 {
	files := []string{path}
	if m := shardRe.FindStringSubmatchIndex(path); m != nil {
		of := path[m[2]:m[3]]
		var n int
		_, _ = fmt.Sscanf(of, "%d", &n)
		files = files[:0]
		for i := 1; i <= n; i++ {
			files = append(files, fmt.Sprintf("%s-%05d-of-%s.gguf", path[:m[0]], i, of))
		}
	}
	var total int64
	for _, f := range files {
		st, err := os.Stat(f)
		if err != nil || st.IsDir() {
			return 0
		}
		total += st.Size()
	}
	return total
}

// chooseLaunchContext picks the one context size compare mode launches every engine with. The base is the
// profile's own value. It is raised towards the deepest level only when weights and KV cache at the larger context
// are estimated to sit entirely in VRAM: a context that pushed layers off the GPU would change the normal results
// of the same launch (BENCHMARK_SPEC §11).
func chooseLaunchContext(p schema.Profile, model string, depths []int, maxContext int, gpus []schema.GPU) schema.LaunchContext {
	def := runner.Profiles(p)
	lc := schema.LaunchContext{Tokens: def.LaunchCtx, BaseTokens: def.LaunchCtx}
	if len(depths) == 0 {
		depths = def.Depths
	}
	deepest := 0
	for _, d := range depths {
		if maxContext <= 0 || d <= maxContext {
			deepest = max(deepest, d)
		}
	}
	keep := func(format string, a ...any) schema.LaunchContext {
		lc.Reason = fmt.Sprintf(format, a...)
		if maxContext > 0 && maxContext < lc.Tokens {
			lc.Tokens = maxContext
			lc.Reason = "--max-context"
		}
		return lc
	}
	if deepest <= lc.Tokens {
		return keep("the profile's context already covers its depths")
	}
	if !strings.EqualFold(filepath.Ext(model), ".gguf") {
		return keep("kept: the KV geometry of this model format is not known")
	}
	info, _, err := gguf.ReadFile(model)
	if err != nil || info.KVBytesPerToken <= 0 {
		return keep("kept: the KV geometry of this model is not known")
	}
	weights := modelWeightBytes(model)
	if weights <= 0 {
		return keep("kept: the size of this model is not known")
	}
	if len(gpus) == 0 {
		return keep("kept: no GPU detected")
	}
	same := gpus[:0:0] // an engine build uses the cards of one vendor
	for _, g := range gpus {
		if g.Vendor == gpus[0].Vendor {
			same = append(same, g)
		}
	}
	levels := append([]int(nil), runner.DeepLevels...)
	levels = append(levels, deepest)
	sort.Sort(sort.Reverse(sort.IntSlice(levels)))
	for _, n := range levels {
		if n > deepest || n <= lc.BaseTokens {
			continue
		}
		if info.ContextLength > 0 && n > info.ContextLength {
			continue // no level between the nominal ones, so a context in between buys nothing
		}
		need, budget, ok := runner.LaunchFit(info, weights, same, n)
		if lc.EstGB == 0 || ok {
			lc.EstGB, lc.BudgetGB = round1(need), round1(budget)
		}
		if ok {
			lc.Tokens = n
			lc.Reason = fmt.Sprintf("raised: weights and KV cache are estimated at %.1f GB of %.1f GB usable VRAM", need, budget)
			return lc
		}
	}
	if lc.EstGB == 0 {
		return keep("kept: the model was not trained for a longer context")
	}
	return keep("kept: a larger context is not estimated to fit entirely in VRAM")
}

func round1(v float64) float64 { return math.Round(v*10) / 10 }
