package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/spf13/cobra"

	"github.com/inferometer/inferometer/client/internal/install"
	"github.com/inferometer/inferometer/client/internal/kld"
	"github.com/inferometer/inferometer/client/internal/manifest"
	"github.com/inferometer/inferometer/client/internal/orchestrator"
	"github.com/inferometer/inferometer/client/internal/refpack"
	"github.com/inferometer/inferometer/schema"
)

// refpackOpts are the flags of `inferometer refpack build`. Building a pack is strictly opt-in: nothing in
// `run` or `compare` ever starts it.
type refpackOpts struct {
	model, kind, device, manifestSrc, cacheDir, server, outDir, revision, baseModel string
	uvBin, uvSHA, source, engines, profile, hfRepo                                  string
	reusePack                                                                       string
	dtype, deps                                                                     string
	compare, upload, yes, allowOffload, noChat                                      bool
	threads                                                                         int
	deviceSet                                                                       bool
	// test hooks
	key           []byte
	readyInterval time.Duration
	uvSpec        *refpack.UVSpec
	httpClient    *http.Client
	runCmd        func(ctx context.Context, argv []string, w io.Writer, capture bool) (string, error)
}

func init() {
	var o refpackOpts
	root := &cobra.Command{Use: "refpack", Short: "Build and contribute reference packs (opt-in)"}
	b := &cobra.Command{
		Use:   "build",
		Short: "Build a reference pack for a model on this machine (optionally compare engines and upload it)",
		Long: "kind=file (a .gguf): runs the 24 oracle prompts on a pinned llama.cpp CPU build and records top-20 raw logprobs.\n" +
			"kind=base (HF directory or repo id with safetensors): runs the refpacks Python tool through a pinned uv.\n" +
			"Base packs are compute-intensive: full-precision weights plus 128-token generation can need tens to hundreds\n" +
			"of GB of RAM/VRAM and hours of runtime; check the preflight plan before proceeding.\n" +
			"Weights are never uploaded. This command is never part of `run` or `compare`.",
		RunE: func(cmd *cobra.Command, args []string) error {
			o.deviceSet = cmd.Flags().Changed("device")
			return runRefpackBuild(cmd.Context(), cmd.InOrStdin(), cmd.OutOrStdout(), o)
		},
	}
	f := b.Flags()
	f.StringVar(&o.model, "model", "", "GGUF file, HF model directory, or HF repo id (required)")
	f.StringVar(&o.kind, "kind", "", "base | file (default: file for a .gguf, base otherwise)")
	f.BoolVar(&o.compare, "compare", false, "after building, run comparative mode on the same model with the new pack as reference")
	f.BoolVar(&o.upload, "upload", false, "upload the pack as a candidate (shows what is sent, asks first unless --yes)")
	f.BoolVar(&o.yes, "yes", false, "assume yes for every prompt (install/launch, upload, questions)")
	f.StringVar(&o.device, "device", "auto", "base packs: auto | cpu | cuda | offload (file packs always use the CPU)")
	f.StringVar(&o.dtype, "dtype", "", "base packs: float32 | bfloat16 (default: chosen by the preflight plan)")
	f.StringVar(&o.deps, "deps", "", "base packs: comma-separated Python deps overriding the pinned set, e.g. torch==2.15.0,transformers==5.24.1")
	f.BoolVar(&o.noChat, "no-chat", false, "base packs: skip the optional chat-template reference pass")
	f.IntVar(&o.threads, "threads", 0, "CPU threads (default: physical cores)")
	f.BoolVar(&o.allowOffload, "allow-offload", false, "base packs: allow very slow disk offload when RAM and VRAM are too small")
	f.StringVar(&o.manifestSrc, "manifest", "", "signed manifest URL or file (default: <server>/manifest.json)")
	f.StringVar(&o.cacheDir, "cache-dir", "", "cache directory (default: user cache dir)")
	f.StringVar(&o.server, "server", "", "Inferometer server base URL for the manifest and --upload (default: https://api.inferometer.fyi)")
	f.StringVar(&o.outDir, "out-dir", "inferometer-refpack", "output directory for the pack and compare runs")
	f.StringVar(&o.revision, "revision", "", "base packs: HF revision (commit sha) to pin")
	f.StringVar(&o.baseModel, "base-model", "", "canonical base model slug, e.g. qwen3.6-35b-a3b (default: derived from --model)")
	f.StringVar(&o.baseModel, "slug", "", "model slug (deprecated alias)")
	deprecatedFlag(b, "slug", "base-model")
	f.StringVar(&o.hfRepo, "hf-repo", "", "base packs from a local directory: the HF repo id to record")
	f.StringVar(&o.reusePack, "reuse-pack", "", "base packs: annotate and upload an existing .json.zst instead of rebuilding (needs --hf-repo)")
	f.StringVar(&o.uvBin, "uv-bin", "", "use this uv binary instead of downloading the pinned one")
	f.StringVar(&o.uvSHA, "uv-sha256", "", "sha256 to verify the downloaded uv against (overrides the built-in pin)")
	f.StringVar(&o.source, "refpacks-src", "", "refpacks Python package: directory or wheel URL (default: $INFEROMETER_REFPACKS_SRC or <binary dir>/refpacks)")
	f.StringVar(&o.engines, "compare-engines", "", "--compare: comma-separated engine ids or names (default: ask)")
	f.StringVar(&o.engines, "engines", "", "--compare: comma-separated engine ids (deprecated alias)")
	deprecatedFlag(b, "engines", "compare-engines")
	f.StringVar(&o.profile, "compare-profile", "quick", "--compare: quick | standard | full")
	f.StringVar(&o.profile, "profile", "quick", "--compare: quick | standard | full (deprecated alias)")
	deprecatedFlag(b, "profile", "compare-profile")
	for _, name := range []string{"uv-bin", "uv-sha256", "deps", "refpacks-src"} {
		hiddenFlag(b, name)
	}
	_ = b.MarkFlagRequired("model")
	root.AddCommand(b)
	rootCmd.AddCommand(root)
}

func (o refpackOpts) run(ctx context.Context, argv []string, w io.Writer, capture bool) (string, error) {
	if o.runCmd != nil {
		return o.runCmd(ctx, argv, w, capture)
	}
	return refpack.Run(ctx, argv, w, capture)
}

func looksLikeRepoID(s string) bool {
	if _, err := os.Stat(s); err == nil {
		return false
	}
	return strings.Count(s, "/") == 1 && !strings.HasPrefix(s, ".") && !strings.HasPrefix(s, "/") && !strings.Contains(s, `\`)
}

var hexRevisionDir = regexp.MustCompile(`^[0-9a-fA-F]{40}$`)

// basePackSlug derives a model slug for a base pack. A local HF snapshot directory is named after the
// commit hash, not the model, so it cannot supply a slug: use --base-model or --hf-repo instead of publishing
// a `<sha>@1` pack.
func basePackSlug(model, hfRepo string, isRepo bool) (string, error) {
	if isRepo {
		return fileSlug(strings.ToLower(filepath.Base(strings.TrimSuffix(model, "/")))), nil
	}
	if hfRepo != "" {
		return fileSlug(strings.ToLower(filepath.Base(strings.TrimSuffix(hfRepo, "/")))), nil
	}
	base := filepath.Base(strings.TrimSuffix(model, string(filepath.Separator)))
	if hexRevisionDir.MatchString(base) {
		return "", fmt.Errorf("local HF snapshot directory %q is named by revision, not model; pass --base-model (or --hf-repo owner/name)", base)
	}
	return fileSlug(strings.ToLower(base)), nil
}

func confirm(in *bufio.Reader, w io.Writer, q string) bool {
	fmt.Fprint(w, q+" [y/N]: ")
	line, _ := in.ReadString('\n')
	l := strings.ToLower(strings.TrimSpace(line))
	return l == "y" || l == "yes"
}

func loadManifest(ctx context.Context, src, server string, key []byte) (*manifest.Manifest, error) {
	src = manifestSource(src, server)
	fo := manifest.FetchOptions{ClientVersion: version}
	if key != nil {
		fo.Key = key
	}
	m, err := manifest.Fetch(ctx, src, fo)
	if err != nil {
		return nil, fmt.Errorf("manifest: %w", err)
	}
	return m, nil
}

func runRefpackBuild(ctx context.Context, stdin io.Reader, w io.Writer, o refpackOpts) error {
	if ctx == nil {
		ctx = context.Background()
	}
	in := bufio.NewReader(stdin)
	if o.kind == "" {
		if strings.HasSuffix(strings.ToLower(o.model), ".gguf") {
			o.kind = refpack.KindFile
		} else {
			o.kind = refpack.KindBase
		}
	}
	if o.kind != refpack.KindFile && o.kind != refpack.KindBase {
		return fmt.Errorf("unknown --kind %q (base|file)", o.kind)
	}
	switch o.device {
	case "", "auto", "cpu", "cuda", "offload":
	default:
		return fmt.Errorf("unknown --device %q (auto|cpu|cuda|offload)", o.device)
	}
	if o.cacheDir == "" {
		d, err := os.UserCacheDir()
		if err != nil {
			return err
		}
		o.cacheDir = filepath.Join(d, "inferometer")
	}
	var hw schema.Hardware
	if hardwareProbe != nil {
		hw = hardwareProbe(ctx)
	}
	res := refpack.DetectResources(hw, o.cacheDir)
	if o.threads <= 0 {
		o.threads = res.Cores
	}
	if err := os.MkdirAll(o.outDir, 0o755); err != nil {
		return err
	}
	if o.kind == refpack.KindFile {
		return buildFileKind(ctx, in, stdin, w, o, hw, res)
	}
	return buildBaseKind(ctx, in, stdin, w, o, hw, res)
}

func buildFileKind(ctx context.Context, in *bufio.Reader, stdin io.Reader, w io.Writer, o refpackOpts, hw schema.Hardware, res refpack.Resources) error {
	fi, err := os.Stat(o.model)
	if err != nil || fi.IsDir() {
		return fmt.Errorf("--kind file needs a GGUF file: %s", filepath.Base(o.model))
	}
	m, err := loadManifest(ctx, o.manifestSrc, o.server, o.key)
	if err != nil {
		return err
	}
	eng, err := refpack.FindEngine(m)
	if err != nil {
		return err
	}
	plan := refpack.Preflight(res, refpack.Need{Kind: refpack.KindFile, ModelGB: float64(fi.Size()) / (1 << 30), DownloadGB: 0.2})
	fmt.Fprintf(w, "Reference pack (file) for %s, %.2f GB\nEngine: %s %s (CPU, %d threads)\n%s", filepath.Base(o.model),
		float64(fi.Size())/(1<<30), eng.Engine, eng.Install.Pin, o.threads, plan.Describe())
	if plan.Path == refpack.PathNone {
		return errors.New(plan.Refusal)
	}
	if !o.yes && !confirm(in, w, "Proceed?") {
		return errors.New("aborted")
	}
	var lastPct int64 = -1
	sha, err := refpack.SHA256File(ctx, o.model, func(d, t int64) {
		if t > 0 && d*100/t != lastPct {
			lastPct = d * 100 / t
			fmt.Fprintf(w, "\rhashing model file: %d%%", lastPct)
		}
	})
	fmt.Fprintln(w)
	if err != nil {
		return err
	}
	fmt.Fprintf(w, "file sha256 %s\n", sha)
	slug := o.baseModel
	if slug == "" {
		slug = modelSlug(o.model)
	}
	sess := &orchestrator.Session{Installer: &orchestrator.Installer{CacheDir: filepath.Join(o.cacheDir, "engines")},
		Model: o.model, Ctx: 2048, Log: w, ReadyInterval: o.readyInterval}
	prov := refpack.ProvenanceFrom(hw, o.threads, version, "cpu")
	pack, err := refpack.BuildFileViaEngine(ctx, sess, eng, refpack.FileOptions{Slug: slug, FileSHA256: sha, Prov: prov}, w)
	if err != nil {
		return err
	}
	data, err := refpack.Encode(pack)
	if err != nil {
		return err
	}
	out := filepath.Join(o.outDir, fileSlug(slug)+".file-"+sha[:12]+"@1.json.zst")
	if err := os.WriteFile(out, data, 0o644); err != nil {
		return err
	}
	fmt.Fprintf(w, "wrote %s (%d bytes)\npack %s\npack file sha256 %s\n", filepath.Base(out), len(data), pack.Pack.Pack, refpack.SHA256Hex(data))
	if o.compare {
		co := compareOpts{model: o.model, engines: o.engines, profile: o.profile, manifestSrc: o.manifestSrc,
			outDir: filepath.Join(o.outDir, "compare"), yes: o.yes, cacheDir: filepath.Join(o.cacheDir, "engines"),
			cooldown: 20 * time.Second, key: o.key, readyInterval: o.readyInterval, pick: true,
			refPack: out, refKind: refpack.KindFile, refPackID: "local:" + sha, refFileSHA: sha}
		if err := runCompare(ctx, in, w, co); err != nil {
			return fmt.Errorf("compare: %w", err)
		}
	}
	return maybeUpload(ctx, in, w, o, data)
}

func buildBaseKind(ctx context.Context, in *bufio.Reader, stdin io.Reader, w io.Writer, o refpackOpts, hw schema.Hardware, res refpack.Resources) error {
	if o.reusePack != "" {
		return reuseBasePack(ctx, in, w, o, hw)
	}
	if o.compare {
		fmt.Fprintln(w, "note: --compare scores safetensors engines against the base pack; it needs the model directory to be served by them")
	}
	isRepo := looksLikeRepoID(o.model)
	var sizeGB float64
	repo := o.hfRepo
	if isRepo {
		repo = o.model
		g, err := refpack.HFSizeGB(ctx, o.httpClient, repo, o.revision)
		if err != nil {
			fmt.Fprintf(w, "warning: could not determine the download size (%v); estimates may be low\n", err)
		}
		sizeGB = g
	} else {
		fi, err := os.Stat(o.model)
		if err != nil || !fi.IsDir() {
			return fmt.Errorf("--kind base needs an HF directory or repo id: %s", filepath.Base(o.model))
		}
		sizeGB = fileOrDirSizeGB(o.model)
		if o.revision == "" {
			o.revision = refpack.RevisionFromPath(o.model)
		}
	}
	dl := 0.0
	if isRepo {
		dl = sizeGB
	}
	switch o.dtype {
	case "", "float32", "bfloat16":
	default:
		return fmt.Errorf("unknown --dtype %q (float32|bfloat16)", o.dtype)
	}
	// Let preflight recompute the whole plan (dtype, fitting, refusal and disk check) instead of patching
	// the chosen path afterwards: a forced dtype must not override --device cuda or skip finishDisk.
	plan := refpack.Preflight(res, refpack.Need{Kind: refpack.KindBase, ModelGB: sizeGB, DownloadGB: dl,
		Device: o.device, AllowOffload: o.allowOffload, Dtype: o.dtype})
	fmt.Fprintf(w, "Reference pack (base) for %s, weights %.1f GB; free RAM %.1f GB, GPUs %d, free disk %.1f GB\n%s",
		filepath.Base(o.model), sizeGB, res.FreeRAMGB, len(res.FreeVRAMGB), res.FreeDiskGB, plan.Describe())
	fmt.Fprintln(w, "WARNING: base-pack generation is very intensive. Full-precision weights plus a 24-prompt x 128-token\n"+
		"reference pass can need tens to hundreds of GB of RAM/VRAM and take from minutes (small model on a GPU)\n"+
		"to many hours or days (large fp32 model on CPU or disk offload). It is not a normal benchmark run.\n"+
		"Keep the machine awake, make sure the free disk includes the weights and any offload cache, and prefer\n"+
		"--dtype bfloat16 or a GPU when the model does not comfortably fit.")
	if plan.Path == refpack.PathNone {
		return errors.New(plan.Refusal)
	}
	if !o.yes && !confirm(in, w, "Proceed?") {
		return errors.New("aborted")
	}
	uv := o.uvBin
	if uv == "" {
		spec := refpack.DefaultUV
		if o.uvSpec != nil {
			spec = *o.uvSpec
		}
		var err error
		if uv, err = refpack.EnsureUV(ctx, spec, o.cacheDir, "", o.uvSHA, o.httpClient); err != nil {
			return err
		}
	}
	src := o.source
	if src == "" {
		src = refpack.DefaultSource()
	}
	if src == "" {
		return errors.New("cannot find the refpacks package: pass --refpacks-src <dir|wheel URL> or set INFEROMETER_REFPACKS_SRC")
	}
	slug := o.baseModel
	if slug == "" {
		var err error
		if slug, err = basePackSlug(o.model, o.hfRepo, isRepo); err != nil {
			return err
		}
	}
	dir := o.model
	bb := refpack.BaseBuild{UV: uv, Source: src, Revision: o.revision, Slug: slug, Device: plan.Device, Dtype: plan.Dtype,
		Threads: o.threads, NoChat: o.noChat}
	if o.deps != "" {
		bb.Deps = append(bb.Deps, strings.FieldsFunc(o.deps, func(r rune) bool { return r == ',' || r == ' ' || r == '\t' })...)
	}
	if plan.Path == refpack.PathOffload {
		bb.OffloadDir = filepath.Join(o.cacheDir, "offload")
	}
	if isRepo {
		fmt.Fprintln(w, "downloading weights from Hugging Face ...")
		p, err := o.run(ctx, bb.SnapshotCommand(repo), w, true)
		if err != nil {
			return fmt.Errorf("download: %w", err)
		}
		lines := strings.Split(p, "\n")
		dir = strings.TrimSpace(lines[len(lines)-1])
		if r := refpack.RevisionFromPath(dir); r != "" {
			bb.Revision = r
		}
	}
	if bb.Revision == "" {
		fmt.Fprintln(w, "warning: no HF revision known; pass --revision so the pack records it")
	}
	fmt.Fprintln(w, "hashing weight files ...")
	weights, err := refpack.WeightHashes(ctx, dir, nil)
	if err != nil {
		return err
	}
	bb.Model = dir
	bb.Out = filepath.Join(o.outDir, slug+"@1.json.zst")
	if _, err := o.run(ctx, bb.Command(), w, false); err != nil {
		return fmt.Errorf("refpacks build: %w", err)
	}
	raw, err := os.ReadFile(bb.Out)
	if err != nil {
		return err
	}
	prov := refpack.ProvenanceFrom(hw, o.threads, version, plan.Device)
	data, err := refpack.AnnotateBase(raw, repo, bb.Revision, weights, prov)
	if err != nil {
		return err
	}
	if err := os.WriteFile(bb.Out, data, 0o644); err != nil {
		return err
	}
	fmt.Fprintf(w, "wrote %s (%d bytes)\npack file sha256 %s\n", filepath.Base(bb.Out), len(data), refpack.SHA256Hex(data))
	if o.compare {
		co := compareOpts{model: dir, engines: o.engines, profile: o.profile, manifestSrc: o.manifestSrc,
			outDir: filepath.Join(o.outDir, "compare"), yes: o.yes, cacheDir: filepath.Join(o.cacheDir, "engines"),
			cooldown: 20 * time.Second, key: o.key, readyInterval: o.readyInterval, pick: true,
			refPack: bb.Out, refKind: refpack.KindBase, refPackID: "local:" + refpack.SHA256Hex(data)}
		if err := runCompare(ctx, in, w, co); err != nil {
			return fmt.Errorf("compare: %w", err)
		}
	}
	return maybeUpload(ctx, in, w, o, data)
}

// reuseBasePack re-annotates an already-built base pack and uploads it. It exists for the case where the
// expensive reference pass finished before a metadata flag (for example --hf-repo for a local directory) was
// known: rebuilding the pack would cost the same hours again.
func reuseBasePack(ctx context.Context, in *bufio.Reader, w io.Writer, o refpackOpts, hw schema.Hardware) error {
	if o.hfRepo == "" {
		return errors.New("--reuse-pack needs --hf-repo owner/name so the pack records its source")
	}
	raw, err := os.ReadFile(o.reusePack)
	if err != nil {
		return err
	}
	// Preserve the measurement identity of the original pack: rebuilding the annotation must not turn a
	// CUDA reference into "cpu" or silently drop a pinned hf_revision. An explicit --device/--revision wins.
	p, err := kld.Decode(raw)
	if err != nil {
		return err
	}
	var meta struct {
		Provenance struct {
			Device string `json:"device"`
		} `json:"provenance"`
	}
	metaRaw, err := refpack.DecodeRaw(raw)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(metaRaw, &meta); err != nil {
		return err
	}
	device := strings.TrimSpace(meta.Provenance.Device)
	if o.deviceSet {
		switch o.device {
		case "cpu", "cuda", "offload":
			device = o.device
		case "auto":
			if device == "" {
				return errors.New("--reuse-pack: --device auto needs the original pack's device; it is missing, so pass --device cpu|cuda|offload")
			}
		default:
			return fmt.Errorf("unknown --device %q (auto|cpu|cuda|offload)", o.device)
		}
	}
	if device == "" {
		return errors.New("--reuse-pack: the original pack has no provenance.device; pass --device cpu|cuda|offload")
	}
	revision := o.revision
	if revision == "" {
		revision = p.BaseModel.HFRevision
	}
	if revision == "" {
		return errors.New("--reuse-pack: the original pack has no base_model.hf_revision; pass --revision so the pack pins its weights")
	}
	fmt.Fprintf(w, "preserving pack identity: device=%s revision=%s\n", device, revision)
	fmt.Fprintln(w, "hashing weight files ...")
	weights, err := refpack.WeightHashes(ctx, o.model, nil)
	if err != nil {
		return err
	}
	prov := refpack.ProvenanceFrom(hw, o.threads, version, device)
	data, err := refpack.AnnotateBase(raw, o.hfRepo, revision, weights, prov)
	if err != nil {
		return err
	}
	if err := os.WriteFile(o.reusePack, data, 0o644); err != nil {
		return err
	}
	fmt.Fprintf(w, "annotated %s (%d bytes)\npack file sha256 %s\n", filepath.Base(o.reusePack), len(data), refpack.SHA256Hex(data))
	return maybeUpload(ctx, in, w, o, data)
}

func maybeUpload(ctx context.Context, in *bufio.Reader, w io.Writer, o refpackOpts, data []byte) error {
	if !o.upload {
		fmt.Fprintln(w, "Not uploaded (pass --upload to contribute this pack as a candidate).")
		return nil
	}
	server := serverURL(o.server)
	if server == "" {
		return errors.New("upload is disabled: no server URL configured")
	}
	if err := refpack.CheckPrivacy(data); err != nil {
		return err
	}
	p, err := kld.Decode(data)
	if err != nil {
		return err
	}
	var meta map[string]json.RawMessage
	if raw, err := refpack.DecodeRaw(data); err == nil && json.Unmarshal(raw, &meta) == nil {
		fmt.Fprintf(w, "Upload preview:\n  pack %s (%s), %d bytes, %d prompts\n  provenance: %s\n  Weights, file paths and host names are not included.\n  Server: %s\n",
			p.Pack, p.Kind, len(data), len(p.Prompts), meta["provenance"], server)
	}
	if !o.yes && !confirm(in, w, "Upload exactly this?") {
		return errors.New("upload cancelled")
	}
	id, err := install.ID()
	if err != nil {
		return err
	}
	r, err := refpack.Upload(ctx, o.httpClient, server, id, data)
	if err != nil {
		return err
	}
	fmt.Fprintf(w, "Uploaded as candidate %s (%s); consensus %d/%d agreeing builds\n", r.CandidateID, r.Status, r.Consensus.NAgreeing, r.Consensus.Needed)
	return nil
}
