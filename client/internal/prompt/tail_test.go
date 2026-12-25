package prompt

import (
	"context"
	"math"
	"strings"
	"testing"

	"github.com/inferometer/inferometer/client/internal/adapters"
)

// Two runs read the same corpus text and end in the same tail; only the nonce line differs. Within a run the texts differ.
func TestEveryRunReadsTheSameTexts(t *testing.T) {
	s := &stub{caps: adapters.Caps{Tokenize: true, RawCompletions: true}}
	const tail = "\n\nThe end of the prompt."
	build := func(run string) []string {
		b, out := New(), []string{}
		for i := range 2 {
			p, n, err := b.BuildWithTail(context.Background(), s, 4096, NonceLine(run, i), "prose", tail)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.HasSuffix(p, tail) || math.Abs(float64(n-4096))/4096 > 0.01 {
				t.Fatalf("%d tokens, ends in %q", n, p[len(p)-30:])
			}
			out = append(out, p[strings.Index(p, "\n")+1:])
		}
		return out
	}
	a, b := build("one"), build("two")
	for i := range a {
		if short := min(len(a[i]), len(b[i])) - len(tail) - 100; a[i][:short] != b[i][:short] {
			t.Errorf("prompt %d differs between two runs", i)
		}
	}
	if a[0][:200] == a[1][:200] {
		t.Error("two prompts of one run are the same")
	}
}
