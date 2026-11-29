package adapters

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/inferometer/inferometer/data"
)

// ErrLoadUnavailable means the engine exposes no load counters (or they are switched off). Callers fail soft:
// the measured point is stored with contamination_check "unavailable" (BENCHMARK_SPEC §6.6).
var ErrLoadUnavailable = errors.New("engine exposes no load counters")

// sumNames adds the samples of every named metric; ok is false when none of the names exists.
func sumNames(pm PromMetrics, names []string) (v float64, ok bool) {
	for _, n := range names {
		if x, found := pm.Values[n]; found {
			v += x
			ok = true
		}
	}
	return v, ok
}

// loadFromProm builds a Load from parsed Prometheus text using the profile's metric names.
func loadFromProm(pm PromMetrics, spec data.APILoad) (Load, bool) {
	var l Load
	run, okRun := sumNames(pm, spec.Running)
	wait, okWait := sumNames(pm, spec.Waiting)
	if okRun {
		l.Running, l.HaveGauges = int(run+0.5), true
		if okWait {
			l.Waiting = int(wait + 0.5)
		}
	}
	l.Requests, l.HaveRequests = sumNames(pm, spec.Requests)
	l.GenTokens, l.HaveTokens = sumNames(pm, spec.Tokens)
	return l, l.HaveGauges || l.HaveRequests || l.HaveTokens
}

// HasLoad reports whether the profile has a `load:` section (LoadAvailability).
func (a *declarative) HasLoad() bool { return a.api.Load != nil }

// Load implements LoadReader from the profile's `load:` section.
func (a *declarative) Load(ctx context.Context) (Load, error) {
	spec := a.api.Load
	if spec == nil {
		return Load{}, ErrLoadUnavailable
	}
	var out Load
	var errs []string
	if pm, err := fetchProm(ctx, &a.base); err == nil {
		if l, ok := loadFromProm(pm, *spec); ok {
			out = l
		}
	} else {
		errs = append(errs, err.Error())
	}
	if spec.Format == "llamacpp" && !out.HaveGauges {
		if busy, err := a.slotsBusy(ctx); err == nil {
			out.Running, out.HaveGauges = busy, true
		} else {
			errs = append(errs, err.Error())
		}
	}
	if !out.HaveGauges && !out.HaveRequests && !out.HaveTokens {
		return Load{}, fmt.Errorf("%w: %s", ErrLoadUnavailable, strings.Join(errs, "; "))
	}
	return out, nil
}

// slotsBusy counts busy slots from llama.cpp GET /slots: `is_processing` (current builds) or `state` != 0 (older).
func (a *declarative) slotsBusy(ctx context.Context) (int, error) {
	var slots []map[string]json.RawMessage
	if err := a.getJSON(ctx, "/slots", &slots); err != nil {
		return 0, err
	}
	busy := 0
	for _, s := range slots {
		if raw, ok := s["is_processing"]; ok {
			var b bool
			if json.Unmarshal(raw, &b) == nil && b {
				busy++
			}
		} else if raw, ok := s["state"]; ok {
			var n int
			if json.Unmarshal(raw, &n) == nil && n != 0 {
				busy++
			}
		}
	}
	return busy, nil
}

var _ LoadReader = (*declarative)(nil)
