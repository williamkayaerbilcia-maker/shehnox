#!/usr/bin/env julia

using Downloads
using LinearAlgebra
using Printf
using Statistics

const PDB_IDS = ("2KII", "2KIL")
const CHAIN_ID = 'A'
const MODEL_NUMBER = 1
const NFRAMES = 41
const STANDARD_RESIDUES = Set([
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
])

struct AtomRecord
    rawline::String
    record::String
    serial::Int
    atomname::String
    altloc::Char
    resname::String
    chain::Char
    resseq::Int
    icode::Char
    x::Float64
    y::Float64
    z::Float64
    occupancy::Float64
    tempfactor::Float64
    element::String
end

coords(atom::AtomRecord) = [atom.x, atom.y, atom.z]

function atom_with_coords(atom::AtomRecord, xyz::AbstractVector{<:Real})
    return AtomRecord(
        atom.rawline,
        atom.record,
        atom.serial,
        atom.atomname,
        atom.altloc,
        atom.resname,
        atom.chain,
        atom.resseq,
        atom.icode,
        Float64(xyz[1]),
        Float64(xyz[2]),
        Float64(xyz[3]),
        atom.occupancy,
        atom.tempfactor,
        atom.element,
    )
end

function col(line::AbstractString, lo::Int, hi::Int)
    lo > lastindex(line) && return ""
    return line[lo:min(hi, lastindex(line))]
end

parse_int_field(line, lo, hi; default = 0) = isempty(strip(col(line, lo, hi))) ? default : parse(Int, strip(col(line, lo, hi)))
parse_float_field(line, lo, hi; default = 0.0) = isempty(strip(col(line, lo, hi))) ? default : parse(Float64, strip(col(line, lo, hi)))

function parse_atom_line(line::String)
    atomname = strip(col(line, 13, 16))
    element = uppercase(strip(col(line, 77, 78)))
    if isempty(element)
        stripped = replace(atomname, r"^[0-9]+" => "")
        letters = filter(isletter, collect(stripped))
        element = isempty(letters) ? "" : uppercase(string(first(letters)))
    end

    return AtomRecord(
        rpad(line, 80),
        strip(col(line, 1, 6)),
        parse_int_field(line, 7, 11),
        atomname,
        isempty(strip(col(line, 17, 17))) ? ' ' : first(col(line, 17, 17)),
        strip(col(line, 18, 20)),
        isempty(strip(col(line, 22, 22))) ? ' ' : first(col(line, 22, 22)),
        parse_int_field(line, 23, 26),
        isempty(strip(col(line, 27, 27))) ? ' ' : first(col(line, 27, 27)),
        parse_float_field(line, 31, 38),
        parse_float_field(line, 39, 46),
        parse_float_field(line, 47, 54),
        parse_float_field(line, 55, 60; default = 1.0),
        parse_float_field(line, 61, 66; default = 0.0),
        element,
    )
end

function keep_atom(atom::AtomRecord; chain_id::Char = CHAIN_ID)
    atom.record == "ATOM" || return false
    atom.chain == chain_id || return false
    atom.resname in STANDARD_RESIDUES || return false
    atom.altloc in (' ', 'A') || return false
    atom.element != "H" || return false
    return true
end

function load_first_model_atoms(path::AbstractString; chain_id::Char = CHAIN_ID)
    atoms = AtomRecord[]
    saw_model = false
    in_target_model = true

    for rawline in eachline(path)
        line = String(rawline)
        if startswith(line, "MODEL")
            saw_model = true
            model_id = parse_int_field(line, 11, lastindex(line); default = 1)
            in_target_model = (model_id == MODEL_NUMBER)
            continue
        elseif startswith(line, "ENDMDL")
            in_target_model && break
            in_target_model = false
            continue
        end

        saw_model && !in_target_model && continue

        if startswith(line, "ATOM  ")
            atom = parse_atom_line(line)
            keep_atom(atom; chain_id) && push!(atoms, atom)
        end
    end

    isempty(atoms) && error("No protein atoms found in model $MODEL_NUMBER chain $chain_id for $path")
    return atoms
end

atom_key(atom::AtomRecord) = (atom.chain, atom.resseq, atom.icode, atom.atomname)

function atom_matrix(atoms::Vector{AtomRecord})
    xyz = Matrix{Float64}(undef, length(atoms), 3)
    for (i, atom) in pairs(atoms)
        xyz[i, 1] = atom.x
        xyz[i, 2] = atom.y
        xyz[i, 3] = atom.z
    end
    return xyz
end

function kabsch(reference::Matrix{Float64}, moving::Matrix{Float64})
    size(reference) == size(moving) || error("Alignment atom sets must have the same size")
    size(reference, 1) >= 3 || error("Need at least 3 atoms for alignment")

    cref = vec(mean(reference; dims = 1))
    cmov = vec(mean(moving; dims = 1))
    cref_row = reshape(cref, 1, :)
    cmov_row = reshape(cmov, 1, :)
    pref = permutedims(reference .- cref_row)
    pmov = permutedims(moving .- cmov_row)

    covariance = pmov * pref'
    svd_result = svd(covariance)
    rotation = svd_result.V * svd_result.U'

    if det(rotation) < 0
        fixed_v = copy(svd_result.V)
        fixed_v[:, end] .*= -1
        rotation = fixed_v * svd_result.U'
    end

    translation = cref - rotation * cmov
    return rotation, translation
end

function transform_point(rotation::AbstractMatrix{<:Real}, translation::AbstractVector{<:Real}, xyz::AbstractVector{<:Real})
    return vec(rotation * xyz + translation)
end

function transform_atoms(atoms::Vector{AtomRecord}, rotation, translation)
    return [atom_with_coords(atom, transform_point(rotation, translation, coords(atom))) for atom in atoms]
end

function rmsd(reference::Matrix{Float64}, moving::Matrix{Float64})
    size(reference) == size(moving) || error("RMSD atom sets must have the same size")
    return sqrt(sum((reference .- moving) .^ 2) / size(reference, 1))
end

function rewrite_xyz(line::String, xyz::AbstractVector{<:Real})
    padded = rpad(line, 80)
    xyz_text = @sprintf("%8.3f%8.3f%8.3f", xyz[1], xyz[2], xyz[3])
    return padded[1:30] * xyz_text * padded[55:end]
end

function pdb_block(atoms::Vector{AtomRecord})
    io = IOBuffer()
    for atom in atoms
        println(io, rewrite_xyz(atom.rawline, coords(atom)))
    end
    println(io, "TER")
    println(io, "END")
    return String(take!(io))
end

function pdb_frames(ref_atoms::Vector{AtomRecord}, mov_atoms::Vector{AtomRecord}; nframes::Int = NFRAMES)
    length(ref_atoms) == length(mov_atoms) || error("Frame atom sets must have the same length")
    nframes >= 2 || error("Need at least two frames")

    io = IOBuffer()
    for frame_idx in 1:nframes
        t = (frame_idx - 1) / (nframes - 1)
        println(io, @sprintf("MODEL     %4d", frame_idx))
        for (a, b) in zip(ref_atoms, mov_atoms)
            xyz = (1 - t) .* coords(a) .+ t .* coords(b)
            println(io, rewrite_xyz(a.rawline, xyz))
        end
        println(io, "TER")
        println(io, "ENDMDL")
    end
    println(io, "END")
    return String(take!(io))
end

function download_pdb(pdb_id::AbstractString, outdir::AbstractString)
    mkpath(outdir)
    destination = joinpath(outdir, string(uppercase(pdb_id), ".pdb"))
    url = "https://files.rcsb.org/download/$(uppercase(pdb_id)).pdb"
    Downloads.download(url, destination)
    return destination
end

function open_in_browser(path::AbstractString)
    command =
        Sys.isapple()  ? `open $path` :
        Sys.iswindows() ? `cmd /c start "" $path` :
        `xdg-open $path`

    try
        run(command)
        return true
    catch err
        @warn "Could not open the browser automatically" path exception = err
        return false
    end
end

function viewer_html(; frames_pdb::String, ref_pdb::String, mov_pdb::String, overlay_rmsd::Float64, ca_count::Int, atom_count::Int)
    return """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>H-NOX Conformation Overlay</title>
  <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
  <style>
    :root {
      color-scheme: light;
      --bg: #eef2f3;
      --panel: rgba(255, 255, 255, 0.92);
      --ink: #13232f;
      --muted: #4d6676;
      --accent: #0c7c59;
      --accent-2: #b74f2a;
      --border: rgba(19, 35, 47, 0.12);
      --shadow: 0 20px 50px rgba(19, 35, 47, 0.14);
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-height: 100vh;
      display: grid;
      place-items: stretch;
      background:
        radial-gradient(circle at top left, rgba(12, 124, 89, 0.16), transparent 35%),
        radial-gradient(circle at top right, rgba(183, 79, 42, 0.14), transparent 32%),
        linear-gradient(180deg, #f7fafb 0%, var(--bg) 100%);
      color: var(--ink);
      font-family: "Avenir Next", "Helvetica Neue", Helvetica, Arial, sans-serif;
    }

    .shell {
      width: min(1180px, calc(100vw - 32px));
      margin: 16px auto;
      display: grid;
      grid-template-columns: minmax(0, 1fr);
      gap: 16px;
    }

    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 24px;
      box-shadow: var(--shadow);
      backdrop-filter: blur(12px);
      overflow: hidden;
    }

    .toolbar {
      padding: 18px 20px 16px;
      display: grid;
      gap: 12px;
    }

    .title-row {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 16px;
      flex-wrap: wrap;
    }

    h1 {
      margin: 0;
      font-size: clamp(1.35rem, 2vw, 1.9rem);
      letter-spacing: 0.01em;
    }

    .meta {
      color: var(--muted);
      font-size: 0.96rem;
    }

    .slider-block {
      display: grid;
      gap: 8px;
    }

    .slider-row {
      display: grid;
      grid-template-columns: 70px minmax(0, 1fr) 70px;
      align-items: center;
      gap: 12px;
      color: var(--muted);
      font-weight: 600;
    }

    input[type="range"] {
      width: 100%;
      accent-color: var(--accent);
      cursor: ew-resize;
    }

    .readout {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      font-size: 0.95rem;
      color: var(--muted);
    }

    .viewer {
      width: 100%;
      height: min(78vh, 860px);
      min-height: 520px;
      background:
        radial-gradient(circle at 22% 20%, rgba(12, 124, 89, 0.10), transparent 18%),
        radial-gradient(circle at 80% 18%, rgba(183, 79, 42, 0.10), transparent 16%),
        linear-gradient(180deg, #fdfefe 0%, #e7edef 100%);
    }

    @media (max-width: 720px) {
      .shell {
        width: min(100vw, calc(100vw - 20px));
        margin: 10px auto;
      }

      .toolbar {
        padding: 16px;
      }

      .slider-row {
        grid-template-columns: 56px minmax(0, 1fr) 56px;
        gap: 8px;
      }

      .viewer {
        min-height: 420px;
        height: 62vh;
      }
    }
  </style>
</head>
<body>
  <div class="shell">
    <section class="card toolbar">
      <div class="title-row">
        <h1>2KII ↔ 2KIL H-NOX Overlay</h1>
        <div class="meta">Model 1, chain A, morph on common heavy atoms with full endpoint overlays</div>
      </div>
      <div class="slider-block">
        <div class="slider-row">
          <span>2KII</span>
          <input id="frameSlider" type="range" min="0" max="$(NFRAMES - 1)" value="0" step="1" />
          <span style="text-align:right;">2KIL</span>
        </div>
        <div class="readout">
          <span id="frameLabel">Frame 1 / $NFRAMES</span>
          <span id="mixLabel">Blend 0.00</span>
        </div>
      </div>
      <div class="readout">
        <span>Aligned on $ca_count common Cα atoms</span>
        <span>Interpolating $atom_count common heavy atoms</span>
        <span>Post-fit Cα RMSD: $(round(overlay_rmsd, digits = 3)) Å</span>
      </div>
    </section>

    <section class="card">
      <div id="viewer" class="viewer"></div>
    </section>
  </div>

  <script>
    const frameSlider = document.getElementById("frameSlider");
    const frameLabel = document.getElementById("frameLabel");
    const mixLabel = document.getElementById("mixLabel");
    const viewer = \$3Dmol.createViewer("viewer", {
      backgroundColor: "rgba(0,0,0,0)",
      antialias: true,
      outline: true
    });

    const framesPdb = String.raw`$frames_pdb`;
    const refPdb = String.raw`$ref_pdb`;
    const movPdb = String.raw`$mov_pdb`;

    viewer.addModelsAsFrames(framesPdb, "pdb");
    viewer.addModel(refPdb, "pdb");
    viewer.addModel(movPdb, "pdb");

    const morphModel = viewer.getModel(0);
    const refModel = viewer.getModel(1);
    const movModel = viewer.getModel(2);

    const backboneAtoms = ["N", "CA", "C", "O"];
    const proteinColors = "spectrum";

    function styleProtein(model, opacity) {
      model.setStyle({}, {});
      model.setStyle({ atom: backboneAtoms }, {
        line: { color: "#2a3740", opacity: opacity, linewidth: 2.0 }
      });
      model.setStyle({ atom: backboneAtoms }, {
        cartoon: { color: proteinColors, opacity: opacity }
      });
      model.setStyle({ atom: backboneAtoms, invert: true }, {
        stick: { colorscheme: "greenCarbon", radius: 0.16, opacity: opacity }
      });
    }

    styleProtein(morphModel, 1.0);
    styleProtein(refModel, 0.18);
    styleProtein(movModel, 0.18);

    function updateFrame() {
      const frame = Number(frameSlider.value);
      const blend = frame / (Number(frameSlider.max) || 1);
      viewer.setFrame(frame);
      frameLabel.textContent = `Frame \${frame + 1} / \${Number(frameSlider.max) + 1}`;
      mixLabel.textContent = `Blend \${blend.toFixed(2)}`;
      viewer.render();
    }

    frameSlider.addEventListener("input", updateFrame);
    viewer.zoomTo();
    viewer.render();
    updateFrame();
  </script>
</body>
</html>
"""
end

function main()
    root = @__DIR__
    pdb_dir = joinpath(root, "pdb")
    out_dir = joinpath(root, "output")
    mkpath(pdb_dir)
    mkpath(out_dir)

    println("Downloading $(join(PDB_IDS, " and ")) from the PDB...")
    pdb_paths = [download_pdb(id, pdb_dir) for id in PDB_IDS]

    println("Parsing model $MODEL_NUMBER, chain $CHAIN_ID...")
    ref_atoms_all = load_first_model_atoms(pdb_paths[1])
    mov_atoms_all = load_first_model_atoms(pdb_paths[2])

    mov_lookup = Dict(atom_key(atom) => atom for atom in mov_atoms_all)
    common_ref_atoms = [atom for atom in ref_atoms_all if haskey(mov_lookup, atom_key(atom))]
    common_mov_atoms = [mov_lookup[atom_key(atom)] for atom in common_ref_atoms]
    isempty(common_ref_atoms) && error("No common heavy atoms were found between $(PDB_IDS[1]) and $(PDB_IDS[2])")

    ca_ref_atoms = [atom for atom in common_ref_atoms if atom.atomname == "CA"]
    ca_mov_atoms = [atom for atom in common_mov_atoms if atom.atomname == "CA"]
    length(ca_ref_atoms) >= 3 || error("Not enough common Cα atoms for alignment")

    rotation, translation = kabsch(atom_matrix(ca_ref_atoms), atom_matrix(ca_mov_atoms))
    aligned_mov_atoms = transform_atoms(common_mov_atoms, rotation, translation)
    aligned_mov_all = transform_atoms(mov_atoms_all, rotation, translation)
    aligned_ca_atoms = [atom for atom in aligned_mov_atoms if atom.atomname == "CA"]
    postfit_rmsd = rmsd(atom_matrix(ca_ref_atoms), atom_matrix(aligned_ca_atoms))

    frames_text = pdb_frames(common_ref_atoms, aligned_mov_atoms)
    ref_text = pdb_block(ref_atoms_all)
    mov_text = pdb_block(aligned_mov_all)

    frames_path = joinpath(out_dir, "h_nox_frames.pdb")
    ref_path = joinpath(out_dir, "2KII_chainA_model1_heavy.pdb")
    mov_path = joinpath(out_dir, "2KIL_chainA_model1_heavy_aligned.pdb")
    html_path = joinpath(out_dir, "h_nox_overlay.html")

    write(frames_path, frames_text)
    write(ref_path, ref_text)
    write(mov_path, mov_text)
    write(
        html_path,
        viewer_html(
            frames_pdb = frames_text,
            ref_pdb = ref_text,
            mov_pdb = mov_text,
            overlay_rmsd = postfit_rmsd,
            ca_count = length(ca_ref_atoms),
            atom_count = length(common_ref_atoms),
        ),
    )

    println()
    println("Wrote:")
    println("  $html_path")
    println("  $frames_path")
    println("  $ref_path")
    println("  $mov_path")
    println()
    println(@sprintf("Common heavy atoms: %d", length(common_ref_atoms)))
    println(@sprintf("Common Cα atoms:    %d", length(ca_ref_atoms)))
    println(@sprintf("Post-fit Cα RMSD:   %.3f Å", postfit_rmsd))

    open_in_browser(html_path)
end

main()
