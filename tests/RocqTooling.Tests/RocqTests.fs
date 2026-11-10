module Composer.Tests.RocqTooling

open System
open System.IO
open Xunit
open BackEnd.LLVM.ArtifactProof

[<Fact>]
let ``Rocq checks Stdlib proofs and refuses invalid or missing proof tools`` () =
    let directory = Path.Combine(Path.GetTempPath(), "composer rocq proof " + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    try
        let inheritedEnvironment = ["PATH"; "OCAMLFIND_CONF"; "OCAMLPATH"] |> List.map (fun key -> key, Environment.GetEnvironmentVariable key)
        let valid = "From Stdlib Require Import ZArith Lia List.\nOpen Scope Z_scope.\nLemma bounds : forall n : Z, 0 <= n -> n < n + 1. Proof. intros; lia. Qed.\n"
        let checkedProof = checkWith "rocq" directory valid |> Result.defaultWith failwith
        Assert.True(File.Exists checkedProof.ObjectPath)
        for key, original in inheritedEnvironment do Assert.Equal(original, Environment.GetEnvironmentVariable key)
        Assert.False(String.IsNullOrWhiteSpace checkedProof.Tool.Version)
        let digest = File.ReadAllBytes checkedProof.Tool.Executable |> Security.Cryptography.SHA256.HashData |> Convert.ToHexString
        Assert.Equal(digest, checkedProof.Tool.Sha256)
        let invalid = "From Stdlib Require Import ZArith Lia List.\nLemma false_claim : False. Proof. exact I. Qed.\n"
        match checkWith "rocq" directory invalid with
        | Ok _ -> failwith "Invalid proof was accepted"
        | Error reason -> Assert.Contains("exited", reason)
        Assert.False(File.Exists checkedProof.ObjectPath, "A stale checked object survived a failed proof")
        match checkWith (Path.Combine(directory, "missing-rocq")) directory valid with
        | Ok _ -> failwith "Missing explicit tool was accepted"
        | Error _ -> ()
    finally
        Directory.Delete(directory, true)
