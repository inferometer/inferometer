package orchestrator

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/klauspost/compress/zstd"
)

// MaxExtractBytes bounds the total extracted size (zip-bomb guard).
const MaxExtractBytes = 16 << 30

// ErrUnsafePath is returned for archive entries that would escape the extraction root.
var ErrUnsafePath = errors.New("unsafe path in archive")

// safeJoin resolves an archive entry name under root, rejecting absolute paths, drive letters and "..".
func safeJoin(root, name string) (string, error) {
	n := strings.ReplaceAll(name, "\\", "/")
	if n == "" || strings.HasPrefix(n, "/") || (len(n) >= 2 && n[1] == ':') || strings.ContainsRune(n, 0) {
		return "", fmt.Errorf("%w: %q", ErrUnsafePath, name)
	}
	for _, p := range strings.Split(n, "/") {
		if p == ".." {
			return "", fmt.Errorf("%w: %q", ErrUnsafePath, name)
		}
	}
	dst := filepath.Join(root, filepath.FromSlash(n))
	if rel, err := filepath.Rel(root, dst); err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("%w: %q", ErrUnsafePath, name)
	}
	return dst, nil
}

// noSymlinkParents verifies no existing parent directory of dst (below root) is a symlink, so an
// earlier symlink entry cannot redirect a later write outside root.
func noSymlinkParents(root, dst string) error {
	rel, _ := filepath.Rel(root, filepath.Dir(dst))
	cur := root
	if rel == "." {
		return nil
	}
	for _, p := range strings.Split(rel, string(filepath.Separator)) {
		cur = filepath.Join(cur, p)
		if fi, err := os.Lstat(cur); err == nil && fi.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("%w: parent %q is a symlink", ErrUnsafePath, cur)
		} else if err != nil {
			return nil
		}
	}
	return nil
}

// symlinkOK reports whether a symlink at dst pointing to target stays inside root.
func symlinkOK(root, dst, target string) bool {
	t := strings.ReplaceAll(target, "\\", "/")
	if strings.HasPrefix(t, "/") || (len(t) >= 2 && t[1] == ':') {
		return false
	}
	res := filepath.Join(filepath.Dir(dst), filepath.FromSlash(t))
	rel, err := filepath.Rel(root, res)
	return err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

type extractor struct {
	root  string
	total int64
}

func (x *extractor) writeFile(dst string, mode os.FileMode, r io.Reader) error {
	if err := noSymlinkParents(x.root, dst); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	if err := noSymlinkParents(x.root, dst); err != nil {
		return err
	}
	if fi, err := os.Lstat(dst); err == nil && fi.Mode()&os.ModeSymlink != 0 {
		return fmt.Errorf("%w: refusing to write through symlink %q", ErrUnsafePath, dst)
	}
	f, err := os.OpenFile(dst, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644|(mode&0o111))
	if err != nil {
		return err
	}
	n, err := io.Copy(f, io.LimitReader(r, MaxExtractBytes-x.total+1))
	x.total += n
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err == nil && x.total > MaxExtractBytes {
		err = errors.New("archive too large")
	}
	return err
}

func (x *extractor) symlink(dst, target string) error {
	if !symlinkOK(x.root, dst, target) {
		return fmt.Errorf("%w: symlink %q -> %q escapes root", ErrUnsafePath, dst, target)
	}
	if err := noSymlinkParents(x.root, dst); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	return os.Symlink(target, dst)
}

// ExtractZip extracts the zip at path into root.
func ExtractZip(path, root string) error {
	zr, err := zip.OpenReader(path)
	if err != nil {
		return err
	}
	defer zr.Close()
	x := &extractor{root: root}
	for _, f := range zr.File {
		dst, err := safeJoin(root, f.Name)
		if err != nil {
			return err
		}
		mode := f.Mode()
		switch {
		case mode&os.ModeSymlink != 0:
			rc, err := f.Open()
			if err != nil {
				return err
			}
			b, _ := io.ReadAll(io.LimitReader(rc, 4096))
			rc.Close()
			if err := x.symlink(dst, string(b)); err != nil {
				return err
			}
		case f.FileInfo().IsDir():
			if err := noSymlinkParents(root, filepath.Join(dst, "x")); err != nil {
				return err
			}
			if err := os.MkdirAll(dst, 0o755); err != nil {
				return err
			}
		case mode.IsRegular():
			rc, err := f.Open()
			if err != nil {
				return err
			}
			err = x.writeFile(dst, mode, rc)
			rc.Close()
			if err != nil {
				return err
			}
		default:
			return fmt.Errorf("%w: special file %q", ErrUnsafePath, f.Name)
		}
	}
	return nil
}

// ExtractTarGz extracts the .tar.gz at path into root.
func ExtractTarGz(path, root string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	defer gz.Close()
	return extractTar(gz, root)
}

// ExtractTarZst extracts the .tar.zst at path into root (Ollama's Linux releases).
func ExtractTarZst(path, root string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	zr, err := zstd.NewReader(f)
	if err != nil {
		return err
	}
	defer zr.Close()
	return extractTar(zr, root)
}

func extractTar(r io.Reader, root string) error {
	tr := tar.NewReader(r)
	x := &extractor{root: root}
	for {
		h, err := tr.Next()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		dst, err := safeJoin(root, h.Name)
		if err != nil {
			return err
		}
		switch h.Typeflag {
		case tar.TypeDir:
			if err := noSymlinkParents(root, filepath.Join(dst, "x")); err != nil {
				return err
			}
			if err := os.MkdirAll(dst, 0o755); err != nil {
				return err
			}
		case tar.TypeReg:
			if err := x.writeFile(dst, os.FileMode(h.Mode), tr); err != nil {
				return err
			}
		case tar.TypeSymlink:
			if err := x.symlink(dst, h.Linkname); err != nil {
				return err
			}
		case tar.TypeXGlobalHeader, tar.TypeXHeader:
		default: // hard links, devices, fifos
			return fmt.Errorf("%w: unsupported entry type %q for %q", ErrUnsafePath, string(h.Typeflag), h.Name)
		}
	}
}
