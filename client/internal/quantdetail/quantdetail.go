// Package quantdetail records how an engine-specific pack is composed (a Strata Compact tier, an
// EXL3 pack, ...), which a single GGUF quant name cannot express.
//
// Strata publishes the facts in GET /metrics (its "engine" object: arch, tier, layers, vocab, spec
// and the expert split between VRAM and the host). FromMetrics reads them fail-soft: an older
// server, a different engine or a malformed body yields nil, never a guessed value. Parse reads the
// --quant-detail flag for packs no endpoint describes (an EXL3 directory, an uploaded run).
package quantdetail

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/inferometer/inferometer/schema"
)

// maxBody caps a /metrics response before it is parsed.
const maxBody = 1 << 20

// metricsTimeout bounds the optional probe so a slow engine never delays a run.
const metricsTimeout = 2 * time.Second

// StrataEngines are the adapter names whose /metrics carries the pack facts. Wrappers keep
// Strata's endpoint, so they qualify too.
var StrataEngines = map[string]bool{"strata": true, "polystrata": true, "rustingstrata": true}

// FromMetrics reads the Strata pack description from GET /metrics. It returns nil when the endpoint
// is absent, unreadable or does not describe the pack; no error is returned because the run must go
// on without it.
func FromMetrics(ctx context.Context, hc *http.Client, baseURL string) *schema.QuantDetail {
	baseURL = strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if baseURL == "" {
		return nil
	}
	if hc == nil {
		hc = &http.Client{}
	}
	ctx, cancel := context.WithTimeout(ctx, metricsTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, baseURL+"/metrics", nil)
	if err != nil {
		return nil
	}
	resp, err := hc.Do(req)
	if err != nil {
		return nil
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxBody))
	if err != nil {
		return nil
	}
	return fromMetricsJSON(body)
}

// fromMetricsJSON maps the "engine" object of a Strata /metrics body. Exported through tests only.
func fromMetricsJSON(body []byte) *schema.QuantDetail {
	var doc struct {
		Engine map[string]any `json:"engine"`
	}
	if json.Unmarshal(body, &doc) != nil || doc.Engine == nil {
		return nil
	}
	e := doc.Engine
	// Only a body that actually describes the pack is accepted: /metrics exists on every Strata
	// build, but only packs that know their layout report "arch" (or a tier/spec).
	arch := str(e, "arch")
	tier := str(e, "tier")
	spec := str(e, "spec")
	if arch == "" && tier == "" && spec == "" {
		return nil
	}
	qv := &schema.QuantDetail{
		Format:   "strata",
		Tier:     tier,
		Geometry: arch,
		Layers:   int(num(e, "layers")),
		Vocab:    int(num(e, "vocab")),
		Source:   "metrics",
	}
	if spec != "" && spec != "0" && spec != "none" {
		qv.Spec = spec
	}
	if kv := str(e, "kv"); kv != "" && kv != "0" {
		qv.KV = kv
	}
	if n, ok := e["embed_host"]; ok {
		if f, ok := asFloat(n); ok {
			qv.EmbedOnHost = f != 0
		}
	}
	if vram, host := num(e, "vram_experts"), num(e, "host_experts"); vram+host > 0 {
		qv.Experts = &schema.QuantPart{Count: int64(vram + host), VRAM: int64(vram), Host: int64(host)}
	}
	if qv.Geometry == "" && qv.Tier == "" && qv.Spec == "" && qv.Experts == nil && qv.Layers == 0 {
		return nil
	}
	return qv
}

// Parse reads --quant-detail. Two forms are accepted:
//
//	'{"format":"exl3","tier":"3.05bpw","geometry":"qwen4exp","ple_bpw":2.5}'
//	tier=Compact,geometry=qwen4exp_q4_lite,ple_bpw=2.5,experts=10240
//
// The JSON form is the schema itself (unknown keys are refused so a typo is caught). The compact
// form accepts the same field names plus "<component>_bpw" / "<component>_bytes" for the experts,
// trunk, PLE and MTP parts.
func Parse(spec string) (*schema.QuantDetail, error) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return nil, nil
	}
	if strings.HasPrefix(spec, "{") {
		dec := json.NewDecoder(strings.NewReader(spec))
		dec.DisallowUnknownFields()
		var qv schema.QuantDetail
		if err := dec.Decode(&qv); err != nil {
			return nil, fmt.Errorf("JSON: %w", err)
		}
		return &qv, nil
	}
	qv := &schema.QuantDetail{}
	for _, pair := range strings.Split(spec, ",") {
		pair = strings.TrimSpace(pair)
		if pair == "" {
			continue
		}
		key, value, ok := strings.Cut(pair, "=")
		if !ok {
			return nil, fmt.Errorf("%q: want key=value", pair)
		}
		key, value = strings.ToLower(strings.TrimSpace(key)), strings.TrimSpace(value)
		if err := setCompact(qv, key, value); err != nil {
			return nil, err
		}
	}
	return qv, nil
}

func setCompact(qv *schema.QuantDetail, key, value string) error {
	switch key {
	case "format":
		qv.Format = value
	case "tier":
		qv.Tier = value
	case "geometry":
		qv.Geometry = value
	case "kv":
		qv.KV = value
	case "spec":
		qv.Spec = value
	case "source":
		qv.Source = value
	case "effective_bpw":
		f, err := parseFloat(key, value)
		if err != nil {
			return err
		}
		qv.EffectiveBPW = &f
	case "layers":
		n, err := parseInt(key, value)
		if err != nil {
			return err
		}
		qv.Layers = int(n)
	case "vocab":
		n, err := parseInt(key, value)
		if err != nil {
			return err
		}
		qv.Vocab = int(n)
	case "embed_on_host":
		b, err := strconv.ParseBool(value)
		if err != nil {
			return fmt.Errorf("%s: want true or false", key)
		}
		qv.EmbedOnHost = b
	case "experts", "trunk", "ple", "mtp":
		// A bare component name sets how many units it holds.
		n, err := parseInt(key, value)
		if err != nil {
			return err
		}
		target := component(qv, key)
		if *target == nil {
			*target = &schema.QuantPart{}
		}
		(*target).Count = n
	default:
		part, field, ok := strings.Cut(key, "_")
		if !ok {
			return fmt.Errorf("unknown field %q", key)
		}
		switch part {
		case "experts", "trunk", "ple", "mtp":
		default:
			return fmt.Errorf("unknown field %q (components: experts, trunk, ple, mtp)", key)
		}
		target := component(qv, part)
		if *target == nil {
			*target = &schema.QuantPart{}
		}
		switch field {
		case "bpw":
			f, err := parseFloat(key, value)
			if err != nil {
				return err
			}
			(*target).BPW = &f
		case "bytes":
			n, err := parseInt(key, value)
			if err != nil {
				return err
			}
			(*target).Bytes = n
		case "count":
			n, err := parseInt(key, value)
			if err != nil {
				return err
			}
			(*target).Count = n
		case "format":
			(*target).Format = value
		case "precision":
			(*target).Precision = value
		default:
			return fmt.Errorf("unknown field %q (components take bpw, bytes, count, format, precision)", key)
		}
	}
	return nil
}

// component returns the pointer slot for one pack component.
func component(qv *schema.QuantDetail, name string) **schema.QuantPart {
	switch name {
	case "trunk":
		return &qv.Trunk
	case "ple":
		return &qv.PLE
	case "mtp":
		return &qv.MTP
	}
	return &qv.Experts
}

func parseFloat(key, value string) (float64, error) {
	f, err := strconv.ParseFloat(value, 64)
	if err != nil {
		return 0, fmt.Errorf("%s: %q is not a number", key, value)
	}
	return f, nil
}

func parseInt(key, value string) (int64, error) {
	n, err := strconv.ParseInt(strings.ReplaceAll(value, "_", ""), 10, 64)
	if err != nil {
		return 0, fmt.Errorf("%s: %q is not an integer", key, value)
	}
	return n, nil
}

// Merge overlays over onto base field by field and returns a new value: an explicit flag wins, a
// fact an engine reported fills the rest. Either side may be nil.
func Merge(base, over *schema.QuantDetail) *schema.QuantDetail {
	if base == nil && over == nil {
		return nil
	}
	out := schema.QuantDetail{}
	if base != nil {
		out = *base
	}
	if over == nil {
		return &out
	}
	if over.Format != "" {
		out.Format = over.Format
	}
	if over.Tier != "" {
		out.Tier = over.Tier
	}
	if over.Geometry != "" {
		out.Geometry = over.Geometry
	}
	if over.EffectiveBPW != nil {
		out.EffectiveBPW = over.EffectiveBPW
	}
	if over.KV != "" {
		out.KV = over.KV
	}
	if over.Spec != "" {
		out.Spec = over.Spec
	}
	if over.Layers != 0 {
		out.Layers = over.Layers
	}
	if over.Vocab != 0 {
		out.Vocab = over.Vocab
	}
	if over.EmbedOnHost {
		out.EmbedOnHost = true
	}
	if over.Source != "" {
		out.Source = over.Source
	}
	out.Experts = mergePart(out.Experts, over.Experts)
	out.Trunk = mergePart(out.Trunk, over.Trunk)
	out.PLE = mergePart(out.PLE, over.PLE)
	out.MTP = mergePart(out.MTP, over.MTP)
	out.Vision = mergePart(out.Vision, over.Vision)
	return &out
}

func mergePart(base, over *schema.QuantPart) *schema.QuantPart {
	if over == nil {
		return base
	}
	out := schema.QuantPart{}
	if base != nil {
		out = *base
	}
	if over.Format != "" {
		out.Format = over.Format
	}
	if over.Precision != "" {
		out.Precision = over.Precision
	}
	if over.BPW != nil {
		out.BPW = over.BPW
	}
	if over.Bytes != 0 {
		out.Bytes = over.Bytes
	}
	if over.Count != 0 {
		out.Count = over.Count
	}
	if over.Ranks != 0 {
		out.Ranks = over.Ranks
	}
	if over.VRAM != 0 {
		out.VRAM = over.VRAM
	}
	if over.VRAMBytes != nil {
		out.VRAMBytes = over.VRAMBytes
	}
	if over.HostBytes != nil {
		out.HostBytes = over.HostBytes
	}
	if over.DiskBytes != nil {
		out.DiskBytes = over.DiskBytes
	}
	if over.Host != 0 {
		out.Host = over.Host
	}
	if over.Rows != 0 {
		out.Rows = over.Rows
	}
	return &out
}

// str returns a trimmed string value, or "" when absent or not a string.
func str(m map[string]any, key string) string {
	s, _ := m[key].(string)
	return strings.TrimSpace(s)
}

// num returns a numeric value, or 0 when absent or not a number.
func num(m map[string]any, key string) float64 {
	f, _ := asFloat(m[key])
	return f
}

func asFloat(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, true
	case float32:
		return float64(n), true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	case json.Number:
		f, err := n.Float64()
		return f, err == nil
	case string:
		f, err := strconv.ParseFloat(strings.TrimSpace(n), 64)
		return f, err == nil
	}
	return 0, false
}
