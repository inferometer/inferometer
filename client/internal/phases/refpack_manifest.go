package phases

import (
	"context"
	"log/slog"
	"os"
	"strings"

	"github.com/inferometer/inferometer/client/internal/manifest"
	"github.com/inferometer/inferometer/client/internal/runner"
	"github.com/inferometer/inferometer/data"
)

// selectManifestRefPack pins the KLD pack from the signed manifest for the model's identity (SPEC §7.4):
// its base-model spelling, a published alias (e.g. a quantized file's name) or the exact weight-file hash.
// It runs in P6 so both `run` and `compare` get the same behaviour without either command having to know
// about the manifest: the CLI has already set ReferencePack/ReferenceFilePack when the user was explicit,
// and those always win. Everything else is fail-soft: no manifest, no network or no matching pack simply
// leaves reference KLD disabled. kld.Load enforces the sha256 from the manifest.
func selectManifestRefPack(ctx context.Context, env *runner.Env) {
	if ReferencePack != "" || ReferenceFilePack != "" || env == nil || env.Run == nil {
		return
	}
	base := ""
	if env.Run.Model.UserConfirmed != nil {
		base = env.Run.Model.UserConfirmed.BaseModel
	}
	if base == "" && len(env.Run.Model.Evidence.ServedIDs) > 0 {
		base = env.Run.Model.Evidence.ServedIDs[0]
	}
	fileSHA := env.Run.Model.Evidence.FileSHA256
	if base == "" && fileSHA == "" {
		return
	}
	src := strings.TrimSpace(os.Getenv("MANIFEST_SRC"))
	if src == "" {
		// INFEROMETER_BASE_URL is the older name for INFEROMETER_SERVER.
		base := strings.TrimSpace(os.Getenv("INFEROMETER_SERVER"))
		if base == "" {
			base = strings.TrimSpace(os.Getenv("INFEROMETER_BASE_URL"))
		}
		if base != "" {
			src = strings.TrimRight(base, "/") + "/manifest.json"
		}
	}
	if src == "" {
		return
	}
	m, err := manifest.Fetch(ctx, src, manifest.FetchOptions{})
	if err != nil {
		slog.Warn("reference pack unavailable: signed manifest could not be loaded", "src", src, "err", err)
		return
	}
	setFromManifest(m, refPackCandidates(base, env.Run.Model.Evidence.FileName), env.Run.Model.Evidence.FileSHA256)
}

// setFromManifest sets the globals only when no pack was explicitly supplied. A known file hash is
// passed through to the matcher so a kind=file pack for that exact file wins over a base pack; a file
// pack selected by its alias/filename goes in the file-pack slot, where it is scored as a file pack.
func setFromManifest(m *manifest.Manifest, candidates []string, fileSHA256 ...string) bool {
	if ReferencePack != "" || ReferenceFilePack != "" {
		return false
	}
	// A run may know only the file hash (no name). Add it as an identity so the exact-hash match does
	// not depend on some other candidate being present.
	if len(fileSHA256) > 0 {
		if h := strings.TrimSpace(strings.ToLower(fileSHA256[0])); h != "" {
			candidates = append(append([]string(nil), candidates...), "file:"+strings.TrimPrefix(h, "file:"))
		}
	}
	for _, c := range candidates {
		rp, ok := manifest.SelectRefPack(m, c, fileSHA256...)
		if !ok {
			continue
		}
		filePack := manifest.IsFileRefPack(rp)
		if filePack {
			ReferenceFilePack, ReferenceFilePackSHA256 = rp.URL, rp.SHA256
		} else {
			ReferencePack, ReferencePackSHA256 = rp.URL, rp.SHA256
		}
		slog.Info("reference pack selected from signed manifest", "pack", rp.ID, "identity", c, "file_pack", filePack)
		return true
	}
	return false
}

// refPackCandidates orders the identities a model may report: the confirmed slug, the file name, then
// catalog base slugs that either starts with (a quantised GGUF file name commonly starts with the base).
func refPackCandidates(base, fileName string) []string {
	out := []string{}
	add := func(s string) {
		s = strings.TrimSpace(s)
		if s == "" {
			return
		}
		for _, v := range out {
			if manifest.NormalizeBaseModel(v) == manifest.NormalizeBaseModel(s) {
				return
			}
		}
		out = append(out, s)
	}
	add(base)
	add(fileName)
	cat, err := data.Load()
	if err == nil {
		normBase, normFile := manifest.NormalizeBaseModel(base), manifest.NormalizeBaseModel(fileName)
		for _, bm := range cat.Models {
			n := manifest.NormalizeBaseModel(bm.Slug)
			if n != "" && (normBase == n || (normBase != "" && strings.HasPrefix(normBase, n+"-")) ||
				normFile == n || (normFile != "" && strings.HasPrefix(normFile, n+"-"))) {
				add(bm.Slug)
			}
		}
	}
	return out
}
