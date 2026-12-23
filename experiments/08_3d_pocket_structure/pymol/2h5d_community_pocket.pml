reinitialize
set ray_opaque_background, off
set antialias, 2
set orthoscopic, on
bg_color white
load /root/dti-dta/data/external/pdbbind/general-set-except-refined/2h5d/2h5d_protein.pdb, protein
load /root/dti-dta/data/external/pdbbind/general-set-except-refined/2h5d/2h5d_pocket.pdb, pocket
load /root/dti-dta/data/external/pdbbind/general-set-except-refined/2h5d/2h5d_ligand.sdf, ligand
hide everything
show cartoon, protein
color gray80, protein
show surface, pocket
set transparency, 0.42, pocket
color marine, pocket
show sticks, ligand
color orange, ligand
select near_pocket, byres protein within 6 of ligand
show sticks, near_pocket
color tv_red, near_pocket
zoom ligand or pocket, 8
ray 1800, 1350
png /root/dti-dta/experiments/08_3d_pocket_structure/figures/2h5d_pocket_render.png, dpi=300
quit
