package upload

import (
	"encoding/json"
	"os"
	"regexp"
	"strings"
)

// A repository name that is known only from a folder of the local Hugging Face cache may be private. It is kept in a
// file next to run.json, not in the document, until the user agrees to include it.

var cacheRepoRe = regexp.MustCompile(`^[A-Za-z0-9][\w.-]*/[\w.-]+$`)

func cacheRepoPath(runPath string) string {
	return strings.TrimSuffix(runPath, ".json") + ".cache-repo.json"
}

type cacheRepoNote struct {
	HFRepo string `json:"hf_repo"`
}

// SaveCacheRepo notes repo for the run at runPath; an empty repo removes the note of an earlier run.
func SaveCacheRepo(runPath, repo string) error {
	p := cacheRepoPath(runPath)
	if repo == "" {
		if err := os.Remove(p); err != nil && !os.IsNotExist(err) {
			return err
		}
		return nil
	}
	b, err := json.Marshal(cacheRepoNote{HFRepo: repo})
	if err != nil {
		return err
	}
	return os.WriteFile(p, b, 0o600)
}

// LoadCacheRepo returns the noted repository, or "".
func LoadCacheRepo(runPath string) string {
	b, err := os.ReadFile(cacheRepoPath(runPath))
	if err != nil {
		return ""
	}
	var n cacheRepoNote
	if json.Unmarshal(b, &n) != nil || !cacheRepoRe.MatchString(n.HFRepo) {
		return ""
	}
	return n.HFRepo
}
