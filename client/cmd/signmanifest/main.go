// Command signmanifest manages the engine manifest signing key and signatures.
//
//	signmanifest keygen [-out key]          writes key (private, base64) and key.pub (public, base64)
//	signmanifest sign   -key key manifest.json   writes manifest.json.sig
//	signmanifest verify -pub key.pub manifest.json
package main

import (
	"crypto/ed25519"
	"encoding/base64"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/inferometer/inferometer/client/internal/manifest"
)

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	var err error
	switch os.Args[1] {
	case "keygen":
		err = keygen(os.Args[2:])
	case "sign":
		err = sign(os.Args[2:])
	case "verify":
		err = verify(os.Args[2:])
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: signmanifest keygen [-out FILE] | sign -key FILE manifest.json | verify -pub FILE manifest.json")
	os.Exit(2)
}

func keygen(args []string) error {
	fs := flag.NewFlagSet("keygen", flag.ExitOnError)
	out := fs.String("out", "inferometer-manifest.key", "private key file (public key goes to FILE.pub)")
	fs.Parse(args)
	pub, priv, err := ed25519.GenerateKey(nil)
	if err != nil {
		return err
	}
	if err := os.WriteFile(*out, []byte(base64.StdEncoding.EncodeToString(priv)+"\n"), 0o600); err != nil {
		return err
	}
	pb := base64.StdEncoding.EncodeToString(pub)
	if err := os.WriteFile(*out+".pub", []byte(pb+"\n"), 0o644); err != nil {
		return err
	}
	fmt.Printf("public key: %s\nbuild with: -ldflags \"-X github.com/inferometer/inferometer/client/internal/manifest.PublicKeyB64=%s\"\n", pb, pb)
	return nil
}

func sign(args []string) error {
	fs := flag.NewFlagSet("sign", flag.ExitOnError)
	keyf := fs.String("key", "", "private key file")
	fs.Parse(args)
	if *keyf == "" || fs.NArg() != 1 {
		usage()
	}
	raw, err := os.ReadFile(*keyf)
	if err != nil {
		return err
	}
	pk, err := base64.StdEncoding.DecodeString(strings.TrimSpace(string(raw)))
	if err != nil || len(pk) != ed25519.PrivateKeySize {
		return fmt.Errorf("invalid private key file")
	}
	data, err := os.ReadFile(fs.Arg(0))
	if err != nil {
		return err
	}
	sig := manifest.Sign(data, ed25519.PrivateKey(pk))
	if err := os.WriteFile(fs.Arg(0)+".sig", []byte(sig+"\n"), 0o644); err != nil {
		return err
	}
	fmt.Println("wrote", fs.Arg(0)+".sig")
	return nil
}

func verify(args []string) error {
	fs := flag.NewFlagSet("verify", flag.ExitOnError)
	pubf := fs.String("pub", "", "public key file (default: compiled-in key)")
	fs.Parse(args)
	if fs.NArg() != 1 {
		usage()
	}
	var key ed25519.PublicKey
	var err error
	if *pubf != "" {
		raw, rerr := os.ReadFile(*pubf)
		if rerr != nil {
			return rerr
		}
		key, err = manifest.ParsePublicKey(string(raw))
	} else {
		key, err = manifest.DefaultKey()
	}
	if err != nil {
		return err
	}
	data, err := os.ReadFile(fs.Arg(0))
	if err != nil {
		return err
	}
	sig, err := os.ReadFile(fs.Arg(0) + ".sig")
	if err != nil {
		return err
	}
	m, err := manifest.Verify(data, sig, key)
	if err != nil {
		return err
	}
	fmt.Printf("OK: %d engines, suite %s\n", len(m.Engines), m.SuiteVersion)
	return nil
}
