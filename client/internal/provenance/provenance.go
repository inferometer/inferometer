// Package provenance builds the audit-only run.provenance section (docs/DATA_MODEL.md §1): which engine
// profile, signed manifest entry and launch argv the client used. Nothing here feeds aggregation.
package provenance

import (
	"crypto/sha256"
	"encoding/hex"
	"path/filepath"
	"strings"

	"github.com/inferometer/inferometer/client/internal/manifest"
	"github.com/inferometer/inferometer/data"
	"github.com/inferometer/inferometer/schema"
	"github.com/inferometer/inferometer/schema/redact"
)

// SHA256Hex is the lowercase hex sha256 of b.
func SHA256Hex(b []byte) string {
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

// ProfileFromYAML identifies a profile by id and the hash of its exact bytes.
func ProfileFromYAML(id string, yaml []byte) *schema.ProfileProvenance {
	if id == "" || len(yaml) == 0 {
		return nil
	}
	return &schema.ProfileProvenance{ID: id, SHA256: SHA256Hex(yaml)}
}

// Profile finds the embedded engine profile for an engine name (catalog id, engine or display name, case
// insensitive; "llama.cpp" matches "llamacpp") and returns its provenance, or nil when none matches.
func Profile(cat *data.Catalog, engineName string) *schema.ProfileProvenance {
	if cat == nil || engineName == "" {
		return nil
	}
	id := strings.ReplaceAll(strings.ToLower(engineName), ".", "")
	for _, e := range cat.Engines {
		if e.ID == id || strings.EqualFold(e.Engine, engineName) || strings.EqualFold(e.Name, engineName) {
			if b, ok := data.EngineProfileYAML(e.ID); ok {
				return ProfileFromYAML(e.ID, b)
			}
			return nil
		}
	}
	return nil
}

// Manifest records the verified manifest and the entry e used from it (compare mode). Nil if m was not
// verified by Verify/Fetch (no hash).
func Manifest(m *manifest.Manifest, e *manifest.Engine) *schema.ManifestProvenance {
	if m == nil || m.SHA256 == "" {
		return nil
	}
	out := &schema.ManifestProvenance{SHA256: m.SHA256, KeyID: m.KeyID, SuiteVersion: m.SuiteVersion}
	if e != nil {
		pe := &schema.ManifestEngineProvenance{
			ID: e.ID, Pin: e.Install.Pin, InstallKind: e.Install.Kind,
			LaunchTemplate: e.Launch, ReadyPath: e.Ready.HTTPGet,
			Channel: e.ChannelOrDefault(),
		}
		for _, a := range e.Install.Assets {
			pe.Assets = append(pe.Assets, schema.ManifestAssetProvenance{Name: a.Name, SHA256: a.SHA256})
		}
		out.Engine = pe
	}
	return out
}

// ScrubArg reduces a path-like token (optionally key=value) to its base name; URLs are kept. This is the
// scrubbing used for engine.launch_cmd_raw: never collect full file paths.
func ScrubArg(t string) string {
	key, val, hasEq := strings.Cut(t, "=")
	if !hasEq {
		key, val = "", t
	}
	if strings.ContainsAny(val, `/\`) && !strings.Contains(val, "://") {
		val = filepath.Base(strings.ReplaceAll(val, `\`, "/"))
		if hasEq {
			return key + "=" + val
		}
		return val
	}
	return t
}

// ScrubArgv removes secrets and private data from argv, then reduces every path with ScrubArg.
func ScrubArgv(argv []string) []string {
	if len(argv) == 0 {
		return nil
	}
	out := redact.Argv(argv)
	for i, a := range out {
		out[i] = ScrubArg(a)
	}
	return out
}
