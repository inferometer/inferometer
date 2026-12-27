// Package modelsize measures the model files an engine was launched with: the exact size of the main weights and,
// apart from it, of the engram table. It reads file headers and directory entries, never tensor data, and it reports
// nothing rather than a number that might cover something else: a missing part, an unfinished download or a container
// it does not know is an error.
//
// Paths go in and never come out. The result carries sizes, a base name, a public repo id and the name of the maker.
package modelsize

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/inferometer/inferometer/client/internal/gguf"
	"github.com/inferometer/inferometer/data/flags"
)

// Timeout bounds Find, so that a sleeping disk or a dead network mount cannot hold up a run.
const Timeout = 5 * time.Second

// Request says what is known about the model files. Every field is optional. The caller must leave everything empty
// for an engine on another machine, and Cmdline empty unless it was given by the user, written by the client, or read
// from the process with the user's consent.
type Request struct {
	Launched   string // the model the client launched the engine with (compare mode)
	EnginePath string // the path the engine reports
	Cmdline    string // the engine's launch command
	Engine     string // catalog id or name of the engine, to read Cmdline
	Cwd        string // where relative paths start; "" = the client's own working directory
	HFRepo     string // repo id the engine reports; its files are looked up in the local Hugging Face cache
}

// Size is the result. EngramBytes is 0 when the model has no engram table.
type Size struct {
	WeightBytes int64
	EngramBytes int64
	FileName    string // base name of the (first) model file; "" for a folder
	HFRepo      string // set when the engine loaded the file from the Hugging Face cache
	Maker       string // who quantized it, as the file's own metadata says (maker.FromGGUF)

	files *[]string // the GGUF files of the model in order; nil for other formats
}

// fingerprintTimeout is generous: 64 short reads and a header take about a second on a slow disk.
const fingerprintTimeout = 15 * time.Second

// Fingerprint returns the fast fingerprint of the measured files (gguf.Fingerprint), "" when they are no GGUF or cannot be read in time.
func (s Size) Fingerprint(ctx context.Context) string {
	if s.files == nil {
		return ""
	}
	ctx, cancel := context.WithTimeout(ctx, fingerprintTimeout)
	defer cancel()
	done := make(chan string, 1)
	go func() { // as in Find: a blocked read is left behind
		fp, err := gguf.Fingerprint(ctx, *s.files)
		if err != nil {
			fp = ""
		}
		done <- fp
	}()
	select {
	case fp := <-done:
		return fp
	case <-ctx.Done():
		return ""
	}
}

// Find measures the model described by q. ok is false when its files cannot be found or not be measured exactly.
func Find(ctx context.Context, q Request) (s Size, ok bool) {
	ctx, cancel := context.WithTimeout(ctx, Timeout)
	defer cancel()
	done := make(chan Size, 1)
	go func() { // a blocked read cannot be cancelled: leave it behind
		var r Size
		defer func() {
			if recover() != nil {
				r = Size{}
			}
			done <- r
		}()
		r = find(q)
	}()
	select {
	case s = <-done:
		return s, s.WeightBytes > 0
	case <-ctx.Done():
		return Size{}, false
	}
}

func find(q Request) Size {
	var args []flags.RawArg
	if q.Cmdline != "" {
		spec, err := flags.SpecFor(strings.ReplaceAll(strings.ToLower(q.Engine), ".", ""))
		if err != nil {
			spec = flags.EngineFlagSpec{} // an engine without a catalog entry: every flag is unknown but still listed
		}
		args = flags.RawArgs(q.Cmdline, spec)
	}
	table, err := tableArg(args, q.Cwd)
	if err != nil {
		return Size{}
	}
	for _, p := range []string{q.Launched, q.EnginePath, modelArg(args, q.Cwd)} {
		if p = resolve(p, q.Cwd); p == "" {
			continue
		}
		s, err := Measure(p, table)
		if errors.Is(err, os.ErrNotExist) {
			continue // a path inside a container, or a model id: another source may know the file
		}
		if err != nil {
			return Size{}
		}
		if p == resolve(q.EnginePath, q.Cwd) {
			s.HFRepo = cacheRepo(p)
		}
		return s
	}
	if dir := cachedRepo(q.HFRepo); dir != "" {
		if s, err := measureSafetensors(dir); err == nil {
			return s
		}
	}
	return Size{}
}

// resolve turns a path into an absolute one. It does not check that the file exists.
func resolve(p, cwd string) string {
	if p = strings.TrimSpace(p); p == "" || strings.Contains(p, "://") {
		return ""
	}
	if rest, ok := strings.CutPrefix(p, "~/"); ok {
		home, err := os.UserHomeDir()
		if err != nil {
			return ""
		}
		return filepath.Join(home, rest)
	}
	if !filepath.IsAbs(p) && cwd != "" {
		return filepath.Join(cwd, p)
	}
	abs, err := filepath.Abs(p)
	if err != nil {
		return ""
	}
	return abs
}

// modelFlags name the model in engines that have no catalog entry, or whose entry does not list the flag. The catalog
// key model_file comes first.
var modelFlags = map[string]bool{"-m": true, "--model": true, "--model-path": true, "--native": true}

// modelArg returns the model path of a launch command as typed, "" when it names none that exists here.
func modelArg(args []flags.RawArg, cwd string) string {
	mapped, known, word := "", "", ""
	for _, a := range args {
		if _, err := os.Stat(resolve(a.Value, cwd)); err != nil || a.Value == "" {
			continue
		}
		switch {
		case a.Key == "model_file":
			mapped = a.Value // the last one wins, as in every engine's parser
		case modelFlags[a.Flag]:
			known = a.Value
		case a.Flag == "" && modelExt[strings.ToLower(filepath.Ext(a.Value))]:
			word = a.Value
		}
	}
	for _, p := range []string{mapped, known, word} {
		if p != "" {
			return p
		}
	}
	return ""
}

var modelExt = map[string]bool{".gguf": true, ".strata": true, ".basalt": true}

// tableArg returns the engram table that the command passes as its own file, whatever the flag is called: the file's
// header says what it is. Two different tables are an error, because only one can be in use.
func tableArg(args []flags.RawArg, cwd string) (*tableFile, error) {
	var found *tableFile
	for _, a := range args {
		if !modelExt[strings.ToLower(filepath.Ext(a.Value))] {
			continue
		}
		p := resolve(a.Value, cwd)
		if found != nil && found.path == p {
			continue
		}
		t, err := readTable(p)
		if err != nil || t == nil {
			continue
		}
		if found != nil {
			return nil, fmt.Errorf("the command names two engram tables")
		}
		found = t
	}
	return found, nil
}

// cacheRepoRE matches a file in the Hugging Face cache: .../models--org--name/snapshots/<revision>/...
var cacheRepoRE = regexp.MustCompile(`[/\\]models--([\w.-]+?)--([\w.-]+)[/\\]snapshots[/\\]`)

func cacheRepo(p string) string {
	if m := cacheRepoRE.FindStringSubmatch(p); m != nil {
		return m[1] + "/" + m[2]
	}
	return ""
}

// cachedRepo returns the folder of a repo in the local Hugging Face cache. With more than one revision there it is not
// known which one the engine loaded, so it returns "".
func cachedRepo(repo string) string {
	org, name, ok := strings.Cut(repo, "/")
	if !ok || org == "" || name == "" || strings.ContainsAny(name, `/\`) || strings.Contains(repo, "..") {
		return ""
	}
	var roots []string
	for _, v := range []string{"HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"} {
		roots = append(roots, os.Getenv(v))
	}
	if v := os.Getenv("HF_HOME"); v != "" {
		roots = append(roots, filepath.Join(v, "hub"))
	}
	if v := os.Getenv("XDG_CACHE_HOME"); v != "" {
		roots = append(roots, filepath.Join(v, "huggingface", "hub"))
	}
	if home, err := os.UserHomeDir(); err == nil {
		roots = append(roots, filepath.Join(home, ".cache", "huggingface", "hub"))
	}
	for _, r := range roots {
		if r == "" {
			continue
		}
		base := filepath.Join(r, "models--"+org+"--"+name, "snapshots")
		revs, err := os.ReadDir(base)
		if err != nil {
			continue
		}
		if len(revs) != 1 {
			return ""
		}
		return filepath.Join(base, revs[0].Name())
	}
	return ""
}
