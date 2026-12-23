# PyMOL community render template.
# Replace placeholders before running:
#   {{PDB_FILE}}, {{LIGAND_SELECTION}}, {{POCKET_SELECTION}},
#   {{COMMUNITY_SELECTIONS}}, {{OUTPUT_PNG}}

reinitialize
load {{PDB_FILE}}, complex
hide everything
bg_color white

show cartoon, complex
color grey80, complex
set cartoon_transparency, 0.18

# Ligand
select ligand, {{LIGAND_SELECTION}}
show sticks, ligand
color orange, ligand

# Pocket residues
select pocket, {{POCKET_SELECTION}}
show surface, pocket
set transparency, 0.35, pocket
color marine, pocket

# Community selections should be expanded as:
# select comm_1, chain A and resi 45+46+47
# color teal, comm_1
# show sticks, comm_1
{{COMMUNITY_SELECTIONS}}

set ray_opaque_background, off
set antialias, 2
orient ligand
ray 2400, 1800
png {{OUTPUT_PNG}}, dpi=300

