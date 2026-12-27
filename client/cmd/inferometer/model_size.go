package main

import (
	"context"
	"fmt"
	"io"
	"slices"
	"strings"

	"github.com/inferometer/inferometer/client/internal/adapters"
	"github.com/inferometer/inferometer/client/internal/benchinfo"
	"github.com/inferometer/inferometer/client/internal/maker"
	"github.com/inferometer/inferometer/client/internal/modelsize"
	"github.com/inferometer/inferometer/schema"
)

// measuredSize is the size of the benchmarked model files and who measured it. The zero value means unknown.
type measuredSize struct {
	modelsize.Size
	source string
}

// findModelSize measures the files of the model a serves. For an engine on another machine it does nothing: a path or
// repo of the same name here is not the file that runs there. Not finding the files is normal and never an error.
func findModelSize(ctx context.Context, local bool, a adapters.Adapter, q modelsize.Request) measuredSize {
	if !local {
		return measuredSize{}
	}
	if p, ok := a.(adapters.LocalModelPathProvider); ok {
		q.EnginePath = p.LocalModelPath()
	}
	if s, ok := modelsize.Find(ctx, q); ok {
		return measuredSize{Size: s, source: schema.SizeSourceFile}
	}
	if r, ok := a.(adapters.ModelBytesReporter); ok && r.ReportedModelBytes() > 0 {
		return measuredSize{Size: modelsize.Size{WeightBytes: r.ReportedModelBytes()}, source: schema.SizeSourceOllama}
	}
	return measuredSize{}
}

// engineReportedRepo is the Hugging Face repo the engine loaded the model from. A benchinfo repo is not used: it may
// name the original of a converted file.
func engineReportedRepo(doc *benchinfo.Doc, m schema.ModelInfo) string {
	if doc != nil {
		return ""
	}
	return m.Evidence.HFRepo
}

// engineReportedMaker is who quantized the model as far as the engine says it: by name, as the publisher, or through the Hugging Face repo it
// loaded. A repo in a benchinfo document is not used, as in engineReportedRepo.
func engineReportedMaker(doc *benchinfo.Doc, m schema.ModelInfo) string {
	if doc != nil {
		return maker.Clean(doc.Model.Quantizer)
	}
	for _, key := range []string{"quantized_by", "publisher"} {
		if s, _ := m.Evidence.Raw[key].(string); maker.Publisher(s) != "" {
			return maker.Publisher(s)
		}
	}
	if s := maker.FromRepo(m.Evidence.HFRepo); s != "" {
		return s
	}
	if len(m.Evidence.ServedIDs) == 1 { // of several models it is not known which one this is
		return maker.FromTag(m.Evidence.ServedIDs[0])
	}
	return ""
}

// setMaker records the maker from the best source that knows it: what the user typed, the file's own metadata, the engine.
func setMaker(id *schema.ModelIdentity, typed, file, engine string) {
	id.Quantizer, id.QuantizerSource = "", ""
	for _, x := range [][2]string{{typed, schema.MakerUser}, {file, schema.MakerFile}, {engine, schema.MakerEngine}} {
		if x[0] != "" {
			id.Quantizer, id.QuantizerSource = x[0], x[1]
			return
		}
	}
}

// takeCacheRepo returns the repository name that is known only from the folder the files are in, and forgets it. A name
// that the user or the engine also states stays.
func (s *measuredSize) takeCacheRepo(cmd string, m schema.ModelInfo) string {
	repo := s.HFRepo
	if repo == "" || m.Evidence.HFRepo == repo || strings.Contains(cmd, repo) || slices.Contains(m.Evidence.ServedIDs, repo) {
		return ""
	}
	s.HFRepo = ""
	return repo
}

func (s measuredSize) apply(e *schema.ModelEvidence) {
	e.SetSize(s.WeightBytes, s.EngramBytes, s.FileName, s.HFRepo, s.source)
}

func (s measuredSize) print(w io.Writer) {
	switch {
	case s.WeightBytes <= 0:
	case s.EngramBytes > 0:
		fmt.Fprintf(w, "Model size: %.1f GB, plus an engram table of %.1f GB\n", float64(s.WeightBytes)/1e9, float64(s.EngramBytes)/1e9)
	default:
		fmt.Fprintf(w, "Model size: %.1f GB\n", float64(s.WeightBytes)/1e9)
	}
}
