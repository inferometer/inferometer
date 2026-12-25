//go:build ignore

// gen.go deterministically synthesizes the code-like text (data/code.txt.gz); mix.py builds the prose. Run:
//
//	cd suite/corpus && go run gen/gen.go
package main

import (
	"bytes"
	"compress/gzip"
	"fmt"
	"os"
	"strings"
)

type rng struct{ s uint64 }

func (r *rng) next() uint64 {
	r.s += 0x9e3779b97f4a7c15
	z := r.s
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}
func (r *rng) n(k int) int            { return int(r.next() % uint64(k)) }
func (r *rng) pick(w []string) string { return w[r.n(len(w))] }

func f(s string) []string { return strings.Fields(s) }

func code(target int) []byte {
	r := &rng{s: 7}
	var b bytes.Buffer
	ids := f("count total index value items buffer result limit offset node queue cache entry key size left right mid")
	types := f("int string float64 bool []byte")
	for b.Len() < target {
		fn := r.pick(ids) + strings.Title(r.pick(ids))
		t := r.pick(types)
		switch r.n(3) {
		case 0:
			fmt.Fprintf(&b, "// %s returns the %s of the %s.\nfunc %s(%s %s, %s int) %s {\n", fn, r.pick(ids), r.pick(ids), fn, r.pick(ids), t, r.pick(ids), t)
			fmt.Fprintf(&b, "\tfor i := 0; i < %d; i++ {\n\t\tif %s > %d {\n\t\t\tcontinue\n\t\t}\n\t\t%s += i * %d\n\t}\n\treturn %s\n}\n\n", 2+r.n(90), r.pick(ids), r.n(50), r.pick(ids), 1+r.n(9), r.pick(ids))
		case 1:
			fmt.Fprintf(&b, "def %s(%s, %s=%d):\n    \"\"\"Compute the %s.\"\"\"\n    out = []\n    for x in range(%d):\n        if x %% %d == 0:\n            out.append(%s + x)\n    return out\n\n", strings.ToLower(fn), r.pick(ids), r.pick(ids), r.n(100), r.pick(ids), 3+r.n(40), 2+r.n(7), r.pick(ids))
		default:
			fmt.Fprintf(&b, "type %s struct {\n\t%s %s\n\t%s %s\n}\n\nfunc (s *%s) Reset() {\n\ts.%s = 0\n\ts.%s = nil\n}\n\n", strings.Title(fn), strings.Title(r.pick(ids)), t, strings.Title(r.pick(ids)), r.pick(types), strings.Title(fn), r.pick(ids), r.pick(ids))
		}
	}
	return b.Bytes()
}

func write(path string, data []byte) {
	var out bytes.Buffer
	zw, _ := gzip.NewWriterLevel(&out, gzip.BestCompression)
	zw.Write(data)
	zw.Close()
	if err := os.WriteFile(path, out.Bytes(), 0o644); err != nil {
		panic(err)
	}
	fmt.Println(path, len(data), "->", out.Len())
}

func main() {
	os.MkdirAll("data", 0o755)
	write("data/code.txt.gz", code(200_000))
}
