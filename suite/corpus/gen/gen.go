//go:build ignore

// gen.go deterministically synthesizes the offline fallback corpus (pseudo-prose + code-like text).
// Used because Project Gutenberg was unreachable when the corpus was built. Run:
//
//	cd suite/corpus && go run gen/gen.go
//
// Replacing data/prose.txt.gz with real public-domain text requires a suite_version MAJOR bump (SPEC §12).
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

var (
	names   = f("Elizabeth Darcy Bennet Holmes Watson Ishmael Ahab Carton Darnay Lucie Harriet Emma Knightley Jane Charles Margaret Thomas Henry Eleanor Edmund Fanny Catherine Walter Arthur Mary Edith Oliver Pip Estella")
	nouns   = f("house garden letter morning evening road window mother father friend sister brother lady gentleman servant carriage table fire door room street village river sea ship captain voyage storm shore harbour winter summer country town church market morning night silence promise secret question answer fortune family opinion manner journey memory idea feeling hour day year moment world heart hand eyes face voice book candle lamp coat hat horse field forest hill valley bridge city court judge clerk lawyer doctor physician stranger neighbour visitor business matter reason situation affair conversation")
	adjs    = f("old young good great small little long dark bright quiet strange kind poor rich proud gentle sudden heavy cold warm pleasant dreadful curious ordinary remarkable certain private public foolish clever careful anxious weary cheerful solemn distant familiar narrow broad ancient modern honest vain eager patient")
	verbs   = f("walked spoke considered remembered believed answered watched followed opened closed crossed entered left found lost wished feared hoped understood noticed observed declared replied suggested continued returned waited gathered carried prepared admired regarded mentioned explained.")
	pverbs  = f("walk speak consider remember believe answer watch follow open close cross enter leave find lose wish fear hope understand notice observe declare reply suggest continue return wait gather carry prepare admire regard mention explain")
	advs    = f("quickly slowly quietly suddenly gravely warmly carefully presently seldom always never often gladly hardly scarcely entirely nearly certainly perhaps indeed")
	preps   = f("in on at by near beyond beside under over across through toward within before after during against among")
	conjs   = f("and but while though because until whenever since although so")
	dets    = f("the the the a an this that his her their our my every some another")
	openers = f("However, Moreover, In truth, At length, For a while, On the following day, After some consideration, To my surprise, It happened that, As it chanced,")
)

func sentence(r *rng) string {
	var b strings.Builder
	clause := func(first bool) {
		subj := ""
		switch r.n(4) {
		case 0:
			subj = r.pick(names)
		case 1:
			subj = "he"
		case 2:
			subj = "she"
		default:
			subj = r.pick(dets) + " " + r.pick(adjs) + " " + r.pick(nouns)
		}
		if first {
			subj = strings.ToUpper(subj[:1]) + subj[1:]
		}
		b.WriteString(subj + " " + strings.TrimSuffix(r.pick(verbs), "."))
		if r.n(3) == 0 {
			b.WriteString(" " + r.pick(advs))
		}
		b.WriteString(" " + r.pick(preps) + " " + r.pick(dets) + " " + r.pick(adjs) + " " + r.pick(nouns))
	}
	if r.n(6) == 0 {
		op := r.pick(openers)
		b.WriteString(op + " ")
		// lower-case start handled by clause(false)
		clause(false)
	} else {
		clause(true)
	}
	for k := r.n(3); k > 0; k-- {
		if r.n(2) == 0 {
			b.WriteString(", " + r.pick(conjs) + " ")
		} else {
			b.WriteString("; ")
		}
		clause(false)
	}
	if r.n(12) == 0 {
		b.WriteString("?")
	} else {
		b.WriteString(".")
	}
	return b.String()
}

func prose(target int) []byte {
	r := &rng{s: 1}
	var b bytes.Buffer
	chap := 1
	for b.Len() < target {
		if b.Len() == 0 || r.n(40) == 0 {
			fmt.Fprintf(&b, "\nCHAPTER %d\n\n", chap)
			chap++
		}
		for s := 3 + r.n(6); s > 0; s-- {
			sent := sentence(r)
			if r.n(10) == 0 {
				sent = "“" + sent + "” said " + r.pick(names) + "."
			}
			b.WriteString(sent + " ")
		}
		b.WriteString("\n\n")
	}
	return b.Bytes()
}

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
	write("data/prose.txt.gz", prose(2_000_000))
	write("data/code.txt.gz", code(200_000))
}
