package phases

import "sync"

// inFlight records, for every request, the most requests that were open at once while it ran.
type inFlight struct {
	mu   sync.Mutex
	open map[int]int // request id -> highest count seen
}

// begin adds a request; done removes it and returns its highest count, itself included.
func (f *inFlight) begin(id int) (done func() int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.open == nil {
		f.open = map[int]int{}
	}
	f.open[id] = 0
	for k, peak := range f.open {
		f.open[k] = max(peak, len(f.open))
	}
	return func() int {
		f.mu.Lock()
		defer f.mu.Unlock()
		peak := f.open[id]
		delete(f.open, id)
		return peak
	}
}
