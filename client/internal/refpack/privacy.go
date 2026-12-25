package refpack

import (
	"encoding/json"
	"fmt"
	"os"
	"os/user"
	"regexp"
	"strings"

	"github.com/inferometer/inferometer/client/internal/kld"
)

var pathLike = regexp.MustCompile(`(^|[\s=("'\[,])((?:~|[A-Za-z]:)?[/\\][^\s"')\],;]+)`)

// winUser matches a Windows account name (DOMAIN\user or MACHINE\user) that the POSIX path regex misses
// because it has no leading slash or drive letter.
var winUser = regexp.MustCompile(`(^|[\s"'=:,])[A-Za-z0-9_.$-]+\\[A-Za-z0-9_.$-]+`)

// CheckPrivacy decodes a pack and fails if any metadata field (everything except prompts and the
// model-generated continuations, which are model output) contains a path, host name or user name.
// Same principles as the run scrubber (client/internal/upload/scrub.go): never upload paths, hostnames, usernames.
func CheckPrivacy(packBytes []byte) error {
	p, err := kld.Decode(packBytes)
	if err != nil {
		return err
	}
	var generic map[string]any
	raw, err := DecodeRaw(packBytes)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, &generic); err != nil {
		return err
	}
	delete(generic, "prompts")
	delete(generic, "chat")
	meta, _ := json.Marshal(generic)
	host, _ := os.Hostname()
	var uname string
	if u, err := user.Current(); err == nil {
		uname = u.Username
	}
	return checkMeta(string(meta), p.Pack, host, uname)
}

func checkMeta(meta, id, host, uname string) error {
	uname = uname[strings.LastIndexAny(uname, `\/`)+1:] // Windows reports DOMAIN\user
	// values only: parse strings out of the JSON to avoid flagging "/" in JSON syntax
	var v any
	_ = json.Unmarshal([]byte(meta), &v)
	var bad []string
	var walk func(path string, x any)
	walk = func(path string, x any) {
		switch t := x.(type) {
		case map[string]any:
			for k, c := range t {
				walk(path+"."+k, c)
			}
		case []any:
			for _, c := range t {
				walk(path, c)
			}
		case string:
			if k := path; strings.HasSuffix(k, "hf_repo") || strings.HasSuffix(k, "tokenizer_id") {
				if strings.HasPrefix(t, "/") || strings.Contains(t, `\`) || (len(t) > 1 && t[1] == ':') {
					bad = append(bad, path+" looks like a local path")
				}
				return
			}
			if pathLike.MatchString(t) {
				bad = append(bad, path+" contains a path")
			}
			if winUser.MatchString(t) {
				bad = append(bad, path+" contains a Windows account name")
			}
			for _, lit := range []string{host, uname} {
				if len(lit) >= 3 && !strings.EqualFold(lit, "localhost") && strings.Contains(strings.ToLower(t), strings.ToLower(lit)) {
					bad = append(bad, path+" contains the host or user name")
				}
			}
		}
	}
	walk("", v)
	if len(bad) > 0 {
		return fmt.Errorf("pack %s fails the privacy check: %s", id, strings.Join(bad, "; "))
	}
	return nil
}
