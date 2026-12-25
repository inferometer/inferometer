//go:build unix

package redact

import (
	"encoding/json"
	"strings"
	"syscall"
	"testing"
	"time"
)

// cpu is the processor time this process has used. Unlike the clock it stands still while the process waits, so a busy
// machine does not change the result.
func cpu(t *testing.T) time.Duration {
	t.Helper()
	var u syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &u); err != nil {
		t.Skip(err)
	}
	return time.Duration(u.Utime.Nano() + u.Stime.Nano())
}

// growth compares the work for one large input with the work for the same number of bytes in 8 small ones. It is about 1
// when the work is proportional to the input, and about 8 when it grows with the square.
func growth(t *testing.T, work func(size int)) float64 {
	t.Helper()
	const small = 8 << 10
	best, rounds := 0.0, 1
	for try := 0; try < 2; { // the lower of two: other work in this process can only add time
		t0 := cpu(t)
		for range 8 * rounds {
			work(small)
		}
		t1 := cpu(t)
		if t1-t0 < 40*time.Millisecond && rounds < 1<<12 {
			rounds *= 2 // too short to measure
			continue
		}
		for range rounds {
			work(8 * small)
		}
		if r := float64(cpu(t)-t1) / float64(t1-t0); try == 0 || r < best {
			best = r
		}
		if best < maxGrowth {
			break
		}
		try++
	}
	return best
}

const maxGrowth = 3

// The server redacts what anybody uploads: no text may cost more than its length explains.
func TestCostGrowsWithTheInputOnly(t *testing.T) {
	units := []string{
		"key=", "GET /a/b ", "GET /a/b", "a.", "a-", "a+", "a_", "a ", "a:", "a=", "= ", ": ", " ", "\n", "\t", `"`, `'`, `\`, `\"`, "{", "}", "-", "--", "/", "//", "~", "~/", ",", "&", "?", "@", ".", "1", "::", "1.", "1.1.1.1",
		"api_key=", "api_key={", "api_key={a}", `api_key="`, `api_key='`, "--api-key ", `--api-key "`, `--api-key '-x `, "--api-key -", "--api-key,", "--api-key,--x", "--api-key a1234567 ", "--api-key none ", "--key-", "--key=", "xpassword", "xtoken", "xkey-",
		"password ", "password 1", "?key=", "&a=1", "?a&", "?key=none&", "--host ", "--host a,", "a,", "a:1,", "--host-", "--rpc a:1,b:2 ", "--prompt ", "--prompt x ", `--prompt "`, `--prompt "a\"`, "--prompt=x ", "-p ", "-p x ", "--hordeconfig a ",
		"/home/a ", "/home/a b c d ", "/home/", "/a/b", "/a/./", "/root ", "/models--a--b", "~a", `\\a\b `, `\\a`, `C:\a `, `C:\`, "C:", `C:\a b c d `, "https://a/", "https://", "a://", "file://", "http://a@", "http://a?key=b ",
		"a@", "a@b", "a@b.", "a.local-", "a.local", "host=", "host ", "user: a ", "DESKTOP-AAAAA", "bearer ", "bearer aaaaaa ", "authorization: ", "sk-", "sk-aaaaaa", "eyJaaaaaaaa.", "-----BEGIN PRIVATE KEY-----", "-----BEGIN ", "version ",
	}
	if testing.Short() {
		units = units[:2] // the two that once took seconds for 32 KB
	}
	for _, unit := range units {
		if g := growth(t, func(n int) { String(strings.Repeat(unit, n/len(unit))) }); g >= maxGrowth {
			t.Errorf("%q repeated: 8 times the length costs %.1f times as much per byte", unit, g)
		}
	}
	for name, make := range map[string]func(n int) string{
		"long flag name, then many keys": func(n int) string {
			return "--api-" + strings.Repeat("x", n/2) + "-key" + strings.Repeat(" a1234567", n/18)
		},
		"placeholders in placeholders": func(n int) string { return strings.Repeat("api_key={", n/9) + "}" },
		"one long word":                func(n int) string { return strings.Repeat("a", n) },
		"many names, one far quote":    func(n int) string { return strings.Repeat(`api_key="a `, n/11) + `"` },
		"long host list after a flag":  func(n int) string { return "--rpc " + strings.Repeat("ab:1,", n/5) },
	} {
		if g := growth(t, func(n int) { String(make(n)) }); g >= maxGrowth {
			t.Errorf("%s: 8 times the length costs %.1f times as much per byte", name, g)
		}
	}
}

// The documents are decoded first: beyond 1,000 levels the JSON encoder of Go checks for loops, which costs more per level.
func TestCostOfNestedDocuments(t *testing.T) {
	nested := func(open, end string) func(int) {
		docs := map[int]any{}
		return func(n int) {
			if docs[n] == nil {
				levels := n / 10 // the decoder stops at 10,000
				var doc any
				if err := json.Unmarshal([]byte(`{"engine":{"flags":`+strings.Repeat(open, levels)+"1"+strings.Repeat(end, levels)+"}}"), &doc); err != nil {
					t.Fatal(err)
				}
				docs[n] = doc
			}
			Options{}.Value(docs[n])
		}
	}
	for name, work := range map[string]func(int){"maps": nested(`{"a":`, "}"), "lists": nested("[", "]")} {
		if g := growth(t, work); g >= maxGrowth {
			t.Errorf("nested %s: 8 times the depth costs %.1f times as much per level", name, g)
		}
	}
}

// Keys come from the machine too, so they count against the limit on scanned text.
func TestKeysCountAgainstTheScanLimit(t *testing.T) {
	flags := map[string]any{}
	for i := range maxScan/1000 + 50 {
		flags[strings.Repeat("a", 1000)+string(rune('a'+i%26))+strings.Repeat("b", i%40)+string(rune('a'+i/26%26))+string(rune('a'+i/676))] = "/home/alice/x"
	}
	n := len(flags)
	if out := Flags(flags); len(out) >= n {
		t.Errorf("%d of %d long keys were kept", len(out), n)
	}
}
