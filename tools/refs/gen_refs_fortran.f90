! This file is part of tad-mctc.
!
! SPDX-Identifier: Apache-2.0
! Copyright (C) 2024 Grimme Group
!
! Licensed under the Apache License, Version 2.0 (the "License");
! you may not use this file except in compliance with the License.
! You may obtain a copy of the License at
!
!     http://www.apache.org/licenses/LICENSE-2.0
!
! Unless required by applicable law or agreed to in writing, software
! distributed under the License is distributed on an "AS IS" BASIS,
! WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
! See the License for the specific language governing permissions and
! limitations under the License.

!> Small standalone tool that dumps the coordination number and its Cartesian
!> gradient for the eleven counting functions tad-mctc's ``ncoord``
!> subpackage implements (``cn_d3``, ``cn_d4``, ``cn_eeq``, ``cn_eeq_en``,
!> ``cn_gfn2``, ``cn_eeqbc``, ``cn_eeqbc_en``, ``cn_eeqbc2025``,
!> ``cn_eeqbc2025_en``, ``cn_eeqbc_gxtb``, ``cn_eeqbc_gxtb_en``), computed
!> by the mctc-lib Fortran library itself.
!>
!> mctc-lib's own ``mctc_ncoord`` module exposes five counting functions
!> (``cn_count%exp``, ``%dftd4``, ``%erf``, ``%erf_en``, ``%dexp``) through
!> one generic constructor and one generic accessor. The six EEQBC variants
!> reuse ``%erf``/``%erf_en`` with commit-pinned covalent radii tables and
!> model parameters for three upstream EEQBC parametrizations:
!>
!> - Original EEQBC (``cn_eeqbc``, ``cn_eeqbc_en``): matches ``tad-mctc``
!>   v0.11.3 and ``thfroitzheim/multicharge`` branch ``eeqbc2026`` at
!>   ``8abf1566a13c9c343d42f27ba9ab7d63b2da2454``.
!> - EEQBC2025 (``cn_eeqbc2025``, ``cn_eeqbc2025_en``): ``grimme-lab/multicharge``
!>   at ``21be57d94b46525eda7b978c8116020580a8d444`` (J. Chem. Phys. 2025,
!>   162, 214109).
!> - EEQBC g-xTB (``cn_eeqbc_gxtb``, ``cn_eeqbc_gxtb_en``):
!>   ``thfroitzheim/multicharge`` branch ``eeqbc-gxtb`` at
!>   ``cefa92a17c708315b222d387df15d751ac75adea`` (ChemRxiv 2025).
!>
!> Commit-pinned parameter tables are retained here instead of linking
!> ``multicharge`` directly because all three upstream commits define the
!> same Fortran module names (``multicharge_param_eeqbc2025``,
!> ``multicharge_param``, ``multicharge_model_eeqbc``) and exported symbols
!> (``get_eeqbc_cov_radii``, ``new_eeqbc2025_model``), preventing a single
!> executable from linking conflicting commits simultaneously. Furthermore,
!> ``multicharge`` exposes no standalone EN getter (the EN adjustments live
!> inline in ``new_eeqbc2025_model``) and would pull in BLAS/LAPACK and an
!> unpinned ``mctc-lib`` HEAD dependency, whereas ``mctc-lib`` v0.5.2 already
!> provides every counting function, ``get_pauling_en``, and
!> ``wrap_to_central_cell``.
!>
!> The steepness/cutoff parameters passed to ``new_ncoord`` below for each
!> variant reproduce tad-mctc's own formulas exactly, not just mctc-lib's
!> library defaults -- ``cn_d3`` and ``cn_gfn2`` need no overrides, ``cn_d4``
!> needs an explicit ``cutoff``, and ``cn_eeq``/``cn_eeq_en`` need an
!> explicit ``kcn``. ``cn_eeq`` here matches the uncapped EEQ construction
!> (no CN cap), not the public ``cn_eeq`` preset (which caps via ``cn_max=8``).
!>
!> Molecular by default: with no lattice on stdin, ``mctc_io``'s
!> ``new(mol, num, xyz)`` leaves ``mol%periodic`` false, so
!> ``ncoord_type%get_cn`` builds a single lattice point at the origin
!> internally -- the correct (and only) input for a finite system. A
!> lattice on stdin is not a different code path: ``get_cn`` (via
!> ``mctc_ncoord``'s ``type.f90``) always calls ``get_lattice_points(
!> mol%periodic, mol%lattice, self%cutoff, lattr)``, and it is *that* call
!> which turns non-periodic into "one lattice point at the origin".
!>
!> Input is read from standard input, as plain whitespace-separated text:
!>
!>     <number of atoms>
!>     <atomic number> <x> <y> <z>   (repeated once per atom, x/y/z in Bohr)
!>     <0 or 1>                      (1 if a lattice follows, 0 if not)
!>
!> and, only when that last flag is ``1``:
!>
!>     <a_x> <a_y> <a_z>             (first lattice vector, in Bohr)
!>     <b_x> <b_y> <b_z>             (second lattice vector, in Bohr)
!>     <c_x> <c_y> <c_z>             (third lattice vector, in Bohr)
!>     <0 or 1> <0 or 1> <0 or 1>    (which of a/b/c is periodic)
!>
!> matching tad-mctc's own convention of lattice vectors as *rows* -- this
!> program transposes them into mctc-lib's column convention
!> (``mol%lattice(:, i)`` is the i-th vector) before calling ``new()``.
!>
!> Output is a single line of JSON on standard output, one ``cn_*``/
!> ``dcn_*dr`` pair per counting function:
!>
!>     {"cn_d3": [...], "dcn_d3dr": [[[...]]], ...,
!>      "cn_eeqbc": [...], "dcn_eeqbcdr": [[[...]]],
!>      "cn_eeqbc_en": [...], "dcn_eeqbc_endr": [[[...]]],
!>      "cn_eeqbc2025": [...], "dcn_eeqbc2025dr": [[[...]]],
!>      "cn_eeqbc2025_en": [...], "dcn_eeqbc2025_endr": [[[...]]],
!>      "cn_eeqbc_gxtb": [...], "dcn_eeqbc_gxtbdr": [[[...]]],
!>      "cn_eeqbc_gxtb_en": [...], "dcn_eeqbc_gxtb_endr": [[[...]]]}
!>
!> ``dcn_*dr`` has shape (nat, nat, 3), written out nested (one JSON array
!> per atom pair), which is the shape and order ``numpy.array(...)``/
!> ``torch.tensor(...)`` reconstruct directly with no reshaping needed on
!> the Python side.
program gen_refs_fortran
   use, intrinsic :: ieee_arithmetic, only : ieee_is_finite
   use, intrinsic :: iso_fortran_env, only : output_unit, error_unit, input_unit
   use mctc_cutoff, only : wrap_to_central_cell
   use mctc_data, only : get_pauling_en
   use mctc_env, only : wp, error_type
   use mctc_io, only : structure_type, new
   use mctc_ncoord, only : new_ncoord, cn_count, ncoord_type
   implicit none

   !> Minimal streaming JSON object writer
   type :: json_writer_type

      !> Output I/O unit
      integer :: unit = output_unit

      !> Whether at least one key-value pair has already been written
      logical :: has_entries = .false.

   end type json_writer_type

   !> Reusable scratch buffers for coordination-number evaluation
   type :: cn_workspace_type

      !> Coordination numbers, shape (nat)
      real(wp), allocatable :: cn(:)

      !> Cartesian CN gradient in mctc-lib layout, shape (3, nat, nat)
      real(wp), allocatable :: dcndr(:, :, :)

      !> Strain derivative buffer required by mctc-lib's gradient branch,
      !> shape (3, 3, nat)
      real(wp), allocatable :: dcndL(:, :, :)

   end type cn_workspace_type

   !> Maximum atomic number covered by the EEQBC parameter tables (H..Lr)
   integer, parameter :: max_z = 103

   !> Element-specific covalent radii (Bohr) for original EEQBC (``cn_eeqbc``
   !> and ``cn_eeqbc_en``), matching tad-mctc v0.11.3 and
   !> ``thfroitzheim/multicharge`` branch ``eeqbc2026`` at
   !> ``8abf1566a13c9c343d42f27ba9ab7d63b2da2454``:
   !> https://github.com/thfroitzheim/multicharge/blob/8abf1566a13c9c343d42f27ba9ab7d63b2da2454/src/multicharge/param/eeqbc2025.f90#L273-L299
   real(wp), parameter :: eeqbc_cov_radii(max_z) = 0.5_wp*[&
      &  1.0873678902_wp,  0.0045628280_wp,  2.8385414023_wp,  2.2369359793_wp, & !1-4
      &  2.2631432568_wp,  2.5556464299_wp,  2.6528219471_wp,  2.5471166478_wp, & !5-8
      &  2.0970520036_wp,  1.1527679853_wp,  3.9222564151_wp,  3.6628112720_wp, & !9-12
      &  3.1200757440_wp,  3.2311571633_wp,  3.3714412240_wp,  3.4966508157_wp, & !13-16
      &  3.1641167151_wp,  1.4177781099_wp,  4.2825156987_wp,  4.0979720404_wp, & !17-20
      &  3.4027683492_wp,  3.1330930644_wp,  3.2083129359_wp,  3.1971240284_wp, & !21-24
      &  3.0122827243_wp,  3.0215412255_wp,  2.9286697665_wp,  2.9318983659_wp, & !25-28
      &  2.9333228012_wp,  3.4211414769_wp,  3.5543149265_wp,  3.3547895521_wp, & !29-32
      &  3.8566746758_wp,  4.0522579752_wp,  3.7055903624_wp,  2.1533955559_wp, & !33-36
      &  4.8750192244_wp,  4.2251415193_wp,  3.8193395754_wp,  3.7700784196_wp, & !37-40
      &  3.8026660286_wp,  3.4791250751_wp,  3.3748738252_wp,  3.3400607232_wp, & !41-44
      &  3.3194948126_wp,  3.5185381046_wp,  3.6974620558_wp,  4.2120386946_wp, & !45-48
      &  4.2834967376_wp,  4.0408029917_wp,  4.1029792717_wp,  4.5056357496_wp, & !49-52
      &  4.1912939737_wp,  3.1889722321_wp,  5.3761906399_wp,  4.9848540155_wp, & !53-56
      &  4.1643020686_wp,  4.2242687055_wp,  4.0906998457_wp,  4.0483164017_wp, & !57-60
      &  4.0130748483_wp,  3.6618368303_wp,  3.8161213688_wp,  3.6044393411_wp, & !61-64
      &  3.7159335631_wp,  3.8610077243_wp,  3.8543967507_wp,  3.7804332520_wp, & !65-68
      &  3.6171475823_wp,  3.6614908934_wp,  3.9127576452_wp,  3.7447075110_wp, & !69-72
      &  3.7737132271_wp,  3.3371881773_wp,  3.3105897209_wp,  3.3868061092_wp, & !73-76
      &  3.4036207674_wp,  3.5310959808_wp,  3.5697281366_wp,  4.3942379403_wp, & !77-80
      &  4.6313791191_wp,  4.3952892419_wp,  4.2961541488_wp,  4.6294486870_wp, & !81-84
      &  4.5547581691_wp,  3.6325616087_wp,  5.0182872162_wp,  4.4284455579_wp, & !85-88
      &  3.7478960318_wp,  2.9868700652_wp,  3.6306659286_wp,  3.8514208797_wp, & !89-92
      &  3.4838982283_wp,  3.5107992105_wp,  3.4255592145_wp,  3.5581888894_wp, & !93-96
      &  3.3079867688_wp,  3.4972376288_wp,  3.4590842861_wp,  3.2327976004_wp, & !97-100
      &  3.4619632872_wp,  3.7360296053_wp,  3.5692246969_wp] !101-103

   !> Element-specific covalent radii (Bohr) for EEQBC2025 (``cn_eeqbc2025``
   !> and ``cn_eeqbc2025_en``), copied verbatim from ``grimme-lab/multicharge``
   !> at ``21be57d94b46525eda7b978c8116020580a8d444``:
   !> https://github.com/grimme-lab/multicharge/blob/21be57d94b46525eda7b978c8116020580a8d444/src/multicharge/param/eeqbc2025.f90#L292-L318
   real(wp), parameter :: eeqbc2025_cov_radii(max_z) = 0.5_wp*[&
      &  1.1980006149_wp,  2.2610217725_wp,  2.3787175190_wp,  2.4632164676_wp, & !1-4
      &  2.4613895807_wp,  2.6763007964_wp,  2.7655085211_wp,  2.6466398902_wp, & !5-8
      &  2.0647114131_wp,  2.2964278893_wp,  3.0473595746_wp,  3.3597126173_wp, & !9-12
      &  2.9413551863_wp,  3.3593150082_wp,  3.7124038217_wp,  3.7950496861_wp, & !13-16
      &  3.6218412465_wp,  2.3368507550_wp,  3.2678005729_wp,  2.6934639460_wp, & !17-20
      &  3.0942813806_wp,  3.1994190934_wp,  3.1865351525_wp,  3.0245247746_wp, & !21-24
      &  2.9516405455_wp,  2.7967091405_wp,  2.8624752847_wp,  2.9325871383_wp, & !25-28
      &  2.8750457420_wp,  3.2880254556_wp,  3.4129389757_wp,  3.5547538315_wp, & !29-32
      &  3.8824044195_wp,  4.1349986852_wp,  3.9489265588_wp,  3.6264077864_wp, & !33-36
      &  3.8936921777_wp,  3.5213571939_wp,  3.2417303558_wp,  3.5464510864_wp, & !37-40
      &  3.6460575764_wp,  3.4102131328_wp,  3.4469009914_wp,  3.3043609242_wp, & !41-44
      &  3.3574938698_wp,  3.4236287446_wp,  3.6341385880_wp,  3.8313216784_wp, & !45-48
      &  3.8271624151_wp,  4.1254263093_wp,  3.9895425056_wp,  4.5341418141_wp, & !49-52
      &  4.6758001321_wp,  4.3188262237_wp,  2.8314213049_wp,  4.8914010315_wp, & !53-56
      &  3.6004533315_wp,  2.8758092017_wp,  2.9967129499_wp,  3.1042023757_wp, & !57-60
      &  3.1982774792_wp,  3.2789382603_wp,  3.3461847191_wp,  3.4000168555_wp, & !61-64
      &  3.4404346695_wp,  3.4674381612_wp,  3.4810273305_wp,  3.4812021775_wp, & !65-68
      &  3.4679627021_wp,  3.4413089043_wp,  3.4012407842_wp,  3.5004027339_wp, & !69-72
      &  3.6576246465_wp,  3.2722427492_wp,  3.4847840299_wp,  3.3869572767_wp, & !73-76
      &  3.4600493844_wp,  3.5857257632_wp,  3.5138481825_wp,  4.0752898970_wp, & !77-80
      &  4.2705802544_wp,  4.3281934906_wp,  4.0616856521_wp,  4.3269140322_wp, & !81-84
      &  4.7950102995_wp,  4.0621301306_wp,  4.7045604278_wp,  4.3693314868_wp, & !85-88
      &  3.2349557337_wp,  2.0334056417_wp,  2.5551666814_wp,  3.0015806363_wp, & !89-92
      &  3.3726475065_wp,  3.6683672921_wp,  3.8887399930_wp,  4.0337656091_wp, & !93-96
      &  4.1034441406_wp,  4.0977755873_wp,  4.0167599494_wp,  3.8603972267_wp, & !97-100
      &  3.6286874194_wp,  3.3216305273_wp,  2.9392265506_wp] !101-103

   !> Element-specific covalent radii (Bohr) for EEQBC g-xTB
   !> (``cn_eeqbc_gxtb`` and ``cn_eeqbc_gxtb_en``), copied verbatim from
   !> ``thfroitzheim/multicharge`` branch ``eeqbc-gxtb`` at
   !> ``cefa92a17c708315b222d387df15d751ac75adea``:
   !> https://github.com/thfroitzheim/multicharge/blob/cefa92a17c708315b222d387df15d751ac75adea/src/multicharge/param/eeqbc2025.f90#L343-L369
   real(wp), parameter :: eeqbc_gxtb_cov_radii(max_z) = 0.5_wp*[&
      &  0.5930850061_wp,  0.6828783524_wp,  2.5060627321_wp,  2.1530174721_wp, & !1-4
      &  2.0808370973_wp,  2.1547612587_wp,  2.3825166136_wp,  2.3845548778_wp, & !5-8
      &  2.2785689025_wp,  1.5895245890_wp,  3.2262348700_wp,  3.0085723165_wp, & !9-12
      &  2.4255063979_wp,  2.8239473425_wp,  3.1186237627_wp,  3.3331763174_wp, & !13-16
      &  3.1216907679_wp,  1.5732371114_wp,  3.2900208529_wp,  3.4202206471_wp, & !17-20
      &  2.9200724722_wp,  3.0066744258_wp,  2.8630113712_wp,  2.8148129713_wp, & !21-24
      &  2.4967937635_wp,  3.0257979292_wp,  3.1144574229_wp,  2.8415686668_wp, & !25-28
      &  2.3076713228_wp,  2.7929299468_wp,  2.9384555000_wp,  3.1211972610_wp, & !29-32
      &  3.3019239452_wp,  3.5482037468_wp,  3.5268705061_wp,  2.3017605635_wp, & !33-36
      &  3.6453427844_wp,  3.6627725418_wp,  3.1732780680_wp,  3.3336121647_wp, & !37-40
      &  3.1865126417_wp,  3.1583027293_wp,  2.9482110819_wp,  3.1853598435_wp, & !41-44
      &  3.2430942807_wp,  3.1951785079_wp,  2.9793621882_wp,  3.1543875559_wp, & !45-48
      &  3.1850367978_wp,  3.5529181164_wp,  3.4500895536_wp,  3.8418786490_wp, & !49-52
      &  3.8953057563_wp,  2.8735372659_wp,  3.7155011702_wp,  3.9719089931_wp, & !53-56
      &  3.1569703924_wp,  3.4936913809_wp,  3.3335208117_wp,  3.9243845028_wp, & !57-60
      &  3.8732096780_wp,  3.1689369113_wp,  3.4987436252_wp,  3.5190884141_wp, & !61-64
      &  3.6663276643_wp,  3.7941855096_wp,  3.6947440641_wp,  3.7383619093_wp, & !65-68
      &  3.7065668579_wp,  3.5989802683_wp,  3.5113445936_wp,  3.3622392888_wp, & !69-72
      &  3.0067203462_wp,  3.0264024510_wp,  2.8716706964_wp,  3.2964048554_wp, & !73-76
      &  3.3131562414_wp,  3.4380505276_wp,  2.9801688586_wp,  3.6006573663_wp, & !77-80
      &  3.4878494275_wp,  4.0080167544_wp,  3.4867375894_wp,  3.8412537998_wp, & !81-84
      &  4.0986699510_wp,  3.0264945260_wp,  4.1292282410_wp,  3.7772409489_wp, & !85-88
      &  1.8907313528_wp,  1.0395376590_wp,  1.9323562902_wp,  3.0573080720_wp, & !89-92
      &  2.7107637944_wp,  3.3756041761_wp,  3.2094752255_wp,  3.2207515613_wp, & !93-96
      &  2.7188494129_wp,  2.7941335957_wp,  3.2020860461_wp,  1.5623494196_wp, & !97-100
      &  2.8208057454_wp,  2.8130190589_wp,  2.7482546063_wp] !101-103

   type(structure_type) :: mol
   type(json_writer_type) :: writer
   type(cn_workspace_type) :: work

   call read_input(input_unit, mol, max_z=max_z)
   call alloc_workspace(work, mol%nat)

   call json_begin(writer, output_unit)

   ! tad_mctc.ncoord.d3.cn_d3: exp counting, kcn=16, cutoff=25 (mctc-lib defaults)
   call eval_and_write(writer, work, "cn_d3", mol, cn_count%exp)

   ! tad_mctc.ncoord.d4.cn_d4: dftd4 counting, cutoff=30 (tad-mctc overrides
   ! mctc-lib's default of 25); kcn/rcov/en/k4/k5/k6 match mctc-lib defaults
   call eval_and_write(writer, work, "cn_d4", mol, cn_count%dftd4, &
      & cutoff=30.0_wp)

   ! Uncapped EEQ construction (matching mctc-lib's uncapped erf CN):
   ! kcn=7.5, cutoff=25, no CN cap (distinct from public cn_eeq's cn_max=8).
   call eval_and_write(writer, work, "cn_eeq", mol, cn_count%erf, kcn=7.5_wp)

   ! tad_mctc.ncoord.gfn2.cn_gfn2: dexp counting, ka=10/kb=20/r_shift=2/
   ! cutoff=25 (mctc-lib defaults)
   call eval_and_write(writer, work, "cn_gfn2", mol, cn_count%dexp)

   ! tad_mctc.ncoord.eeq.cn_eeq_en: erf_en counting, kcn=2.60 (tad-mctc
   ! overrides mctc-lib's erf_en default of 2.65)
   call eval_and_write(writer, work, "cn_eeq_en", mol, cn_count%erf_en, &
      & kcn=2.60_wp)

   ! Original EEQBC (tad-mctc v0.11.3): erf counting, kcn=2.0, norm_exp=0.75,
   ! cutoff=25, eeqbc_cov_radii, no CN cap.
   call eval_and_write(writer, work, "cn_eeqbc", mol, cn_count%erf, &
      & kcn=2.0_wp, norm_exp=0.75_wp, cutoff=25.0_wp, &
      & rcov=eeqbc_cov_radii(mol%num))

   ! Original EEQBC EN-weighted: erf_en counting, same kcn/norm_exp/cutoff/
   ! radii with mctc-lib's unnormalized Pauling EN (default).
   call eval_and_write(writer, work, "cn_eeqbc_en", mol, cn_count%erf_en, &
      & kcn=2.0_wp, norm_exp=0.75_wp, cutoff=25.0_wp, &
      & rcov=eeqbc_cov_radii(mol%num))

   ! EEQBC2025 (grimme-lab/multicharge @ 21be57d94b46525eda7b978c8116020580a8d444,
   ! param.f90#L87-L89, model/eeqbc.f90#L175-L183): erf counting, kcn=2.0,
   ! norm_exp=0.75, cutoff=25, eeqbc2025_cov_radii, no CN cap.
   call eval_and_write(writer, work, "cn_eeqbc2025", mol, cn_count%erf, &
      & kcn=2.0_wp, norm_exp=0.75_wp, cutoff=25.0_wp, &
      & rcov=eeqbc2025_cov_radii(mol%num))

   ! EEQBC2025 EN-weighted: erf_en counting, same kcn/norm_exp/cutoff/radii
   ! with fluorine-normalized Pauling EN and actinide adjustments.
   call eval_and_write(writer, work, "cn_eeqbc2025_en", mol, cn_count%erf_en, &
      & kcn=2.0_wp, norm_exp=0.75_wp, cutoff=25.0_wp, &
      & rcov=eeqbc2025_cov_radii(mol%num), en=get_eeqbc2025_en(mol%num))

   ! EEQBC g-xTB (thfroitzheim/multicharge @ cefa92a17c708315b222d387df15d751ac75adea,
   ! param.f90#L87-L88, model/eeqbc.f90#L184-L190): erf counting, kcn=1.80,
   ! norm_exp=1.0, cutoff=35, eeqbc_gxtb_cov_radii, no CN cap.
   call eval_and_write(writer, work, "cn_eeqbc_gxtb", mol, cn_count%erf, &
      & kcn=1.80_wp, norm_exp=1.0_wp, cutoff=35.0_wp, &
      & rcov=eeqbc_gxtb_cov_radii(mol%num))

   ! EEQBC g-xTB EN-weighted: erf_en counting, same kcn/norm_exp/cutoff/radii
   ! with the identical fluorine-normalized EN table of EEQBC2025.
   call eval_and_write(writer, work, "cn_eeqbc_gxtb_en", mol, cn_count%erf_en, &
      & kcn=1.80_wp, norm_exp=1.0_wp, cutoff=35.0_wp, &
      & rcov=eeqbc_gxtb_cov_radii(mol%num), en=get_eeqbc2025_en(mol%num))

   call json_end(writer)


contains


!> Print an error message to standard error and abort with exit code 1.
subroutine fail(message)

   !> Diagnostic error message
   character(len=*), intent(in) :: message

   write(error_unit, "(a)") trim(message)
   error stop 1
end subroutine fail


!> Read a molecular or periodic structure from an input unit and wrap
!> periodic coordinates into the central cell.
subroutine read_input(unit, mol, max_z)

   !> Input I/O unit
   integer, intent(in) :: unit

   !> Populated mctc-lib structure
   type(structure_type), intent(out) :: mol

   !> Maximum supported atomic number
   integer, intent(in) :: max_z

   integer :: nat, iat, is_periodic, ivec, stat
   integer :: periodic_flag(3)
   integer, allocatable :: num(:)
   real(wp), allocatable :: xyz(:, :)
   real(wp) :: lattice(3, 3)
   logical :: periodic(3)
   character(len=256) :: msg, err

   read(unit, *, iostat=stat, iomsg=msg) nat
   if (stat /= 0) call fail("Failed to read number of atoms: " // trim(msg))

   if (nat < 1) call fail("Number of atoms must be positive")

   allocate(num(nat), xyz(3, nat))
   do iat = 1, nat
      read(unit, *, iostat=stat, iomsg=msg) &
         & num(iat), xyz(1, iat), xyz(2, iat), xyz(3, iat)
      if (stat /= 0) then
         write(err, "(a, i0, a, a)") &
            & "Failed to read atom ", iat, ": ", trim(msg)
         call fail(err)
      end if

      if (num(iat) < 1 .or. num(iat) > max_z) then
         write(err, "(a, i0, a, i0, a, i0, a)") &
            & "Atomic number ", num(iat), " at atom ", iat, &
            & " is out of supported range (1..", max_z, ")"
         call fail(err)
      end if
   end do

   read(unit, *, iostat=stat, iomsg=msg) is_periodic
   if (stat /= 0) call fail("Failed to read periodicity flag: " // trim(msg))

   if (is_periodic /= 0 .and. is_periodic /= 1) then
      call fail("Periodicity flag must be 0 or 1")
   end if

   if (is_periodic == 1) then
      ! mctc-lib stores lattice vectors as columns (lattice(:, i) is the
      ! i-th vector, see mctc/cutoff.f90's own get_lattice_points), so
      ! reading input row `ivec` (tad-mctc's row convention) straight into
      ! column `ivec` here is the transpose, with no separate step.
      do ivec = 1, 3
         read(unit, *, iostat=stat, iomsg=msg) &
            & lattice(1, ivec), lattice(2, ivec), lattice(3, ivec)
         if (stat /= 0) then
            write(err, "(a, i0, a, a)") &
               & "Failed to read lattice vector ", ivec, ": ", trim(msg)
            call fail(err)
         end if
      end do

      read(unit, *, iostat=stat, iomsg=msg) &
         & periodic_flag(1), periodic_flag(2), periodic_flag(3)
      if (stat /= 0) then
         call fail("Failed to read periodicity mask: " // trim(msg))
      end if

      if (any(periodic_flag /= 0 .and. periodic_flag /= 1)) then
         call fail("Periodicity mask entries must be 0 or 1")
      end if
      periodic = periodic_flag /= 0

      ! `get_translations` (mctc/cutoff.f90), which `get_cn` uses to size
      ! its periodic image search, sizes that search from the lattice
      ! alone -- it has no way to see that an atom sits outside the
      ! primary cell, and silently under-counts real neighbours for one
      ! that does. mctc-lib's own `wrap_to_central_cell` establishes the
      ! precondition that search assumes; a raw crystallographic geometry
      ! (e.g. mstore's x23 cells, some of whose atoms sit more than one
      ! full lattice vector outside `[0, 1)`) is not guaranteed to satisfy
      ! it on its own, so this tool must apply it itself before `new()`,
      ! same as tad-mctc's own periodic paths do (`wrap_to_central_cell`
      ! in `tad_mctc.ncoord.common`/`tad_mctc.neighbor.list`).
      call wrap_to_central_cell(xyz, lattice, periodic)

      call new(mol, num, xyz, lattice=lattice, periodic=periodic)
   else
      call new(mol, num, xyz)
   end if
end subroutine read_input


!> Allocate reusable coordination-number and gradient scratch buffers.
subroutine alloc_workspace(work, nat)

   !> Reusable scratch workspace
   type(cn_workspace_type), intent(out) :: work

   !> Number of atoms
   integer, intent(in) :: nat

   allocate(work%cn(nat), work%dcndr(3, nat, nat), work%dcndL(3, 3, nat))
end subroutine alloc_workspace


!> Compute the fluorine-normalized Pauling electronegativities shared by
!> EEQBC2025 and EEQBC g-xTB. Identical in both upstream constructors:
!> https://github.com/grimme-lab/multicharge/blob/21be57d94b46525eda7b978c8116020580a8d444/src/multicharge/param.f90#L107-L115
!> https://github.com/thfroitzheim/multicharge/blob/cefa92a17c708315b222d387df15d751ac75adea/src/multicharge/param.f90#L111-L119
!>
!> Performs four explicit steps independent of any future actinide updates in
!> mctc-lib's ``pauling_en`` table:
!>   1. Restrict atomic numbers to ``1..max_z`` (H..Lr) using ``get_pauling_en``.
!>   2. Overwrite all actinides (Z = 90..103, Th..Lr) with ``1.30``.
!>   3. Apply the 10 upstream Fr/Ac/actinide overrides.
!>   4. Normalize by the fluorine Pauling electronegativity (``3.98``).
function get_eeqbc2025_en(num) result(en)

   !> Per-species atomic numbers
   integer, intent(in) :: num(:)

   !> Fluorine-normalized electronegativities matching ``num``
   real(wp) :: en(size(num))

   integer, parameter :: actinide_start = 90
   real(wp), parameter :: actinide_default_en = 1.30_wp
   real(wp), parameter :: en_norm = 3.98_wp
   real(wp), parameter :: en_fr = 0.80_wp
   real(wp), parameter :: en_ac = 1.00_wp
   real(wp), parameter :: en_act_low = 1.10_wp
   real(wp), parameter :: en_act_mid = 1.20_wp

   integer :: i, z

   if (any(num < 1 .or. num > max_z)) then
      call fail("EEQBC2025 electronegativity is only defined for Z = 1..103")
   end if

   do i = 1, size(num)
      z = num(i)

      ! Step 1: start from mctc-lib Pauling EN restricted to Z = 1..103
      en(i) = get_pauling_en(z)

      ! Step 2: set Z = 90..103 (Th..Lr) explicitly to the default 1.30
      if (z >= actinide_start) en(i) = actinide_default_en

      ! Step 3: apply the 10 upstream Fr/Ac/actinide overrides
      select case (z)
      case (87)
         en(i) = en_fr
      case (89)
         en(i) = en_ac
      case (90, 91, 92, 95)
         en(i) = en_act_low
      case (93, 94, 97, 103)
         en(i) = en_act_mid
      end select

      ! Step 4: normalize by fluorine Pauling EN (3.98)
      en(i) = en(i) / en_norm
   end do
end function get_eeqbc2025_en


!> Build one coordination-number evaluator, compute CN and its Cartesian
!> gradient into reusable scratch buffers, and write them into the streaming
!> JSON object under ``<name>`` and ``d<name>dr``.
subroutine eval_and_write(writer, work, name, mol, cn_count_type, &
      & kcn, cutoff, cut, norm_exp, rcov, en)

   !> Streaming JSON writer state
   type(json_writer_type), intent(inout) :: writer

   !> Reusable CN and derivative scratch buffers
   type(cn_workspace_type), intent(inout) :: work

   !> Variant name used as the CN JSON key (gradient key is ``d<name>dr``)
   character(len=*), intent(in) :: name

   !> Molecular or periodic structure
   type(structure_type), intent(in) :: mol

   !> Counting-function enumerator from ``mctc_ncoord``
   integer, intent(in) :: cn_count_type

   !> Optional steepness parameter
   real(wp), intent(in), optional :: kcn

   !> Optional real-space cutoff (Bohr)
   real(wp), intent(in), optional :: cutoff

   !> Optional maximum coordination-number cap
   real(wp), intent(in), optional :: cut

   !> Optional radii-sum normalization exponent
   real(wp), intent(in), optional :: norm_exp

   !> Optional per-species covalent radii (Bohr)
   real(wp), intent(in), optional :: rcov(:)

   !> Optional per-species electronegativities
   real(wp), intent(in), optional :: en(:)

   class(ncoord_type), allocatable :: ncoord
   type(error_type), allocatable :: error

   if (len_trim(name) == 0) call fail("Variant name must not be empty")

   call new_ncoord(ncoord, mol, cn_count_type, error, kcn=kcn, cutoff=cutoff, &
      & cut=cut, norm_exp=norm_exp, rcov=rcov, en=en)
   if (allocated(error)) call fail(trim(name) // ": " // error%message)

   ! get_coordination_number only takes the gradient branch (vs. the
   ! value-only one) when BOTH dcndr and dcndL are present -- dcndL
   ! (strain derivative) is not needed by this reference generator and is
   ! discarded, but must be passed to make get_cn compute dcndr at all.
   call ncoord%get_cn(mol, work%cn, work%dcndr, work%dcndL)

   if (.not. (all(ieee_is_finite(work%cn)) &
         & .and. all(ieee_is_finite(work%dcndr)))) then
      call fail(trim(name) // ": non-finite CN or gradient value")
   end if

   call json_write_key(writer, name)
   call write_vector(writer%unit, work%cn)

   call json_write_key(writer, "d" // trim(name) // "dr")
   call write_grad(writer%unit, work%dcndr)
end subroutine eval_and_write


!> Begin a single-line JSON object on the given I/O unit.
subroutine json_begin(writer, unit)

   !> Streaming JSON writer state
   type(json_writer_type), intent(out) :: writer

   !> Output I/O unit
   integer, intent(in) :: unit

   writer%unit = unit
   writer%has_entries = .false.
   write(writer%unit, "(a)", advance="no") "{"
end subroutine json_begin


!> Write a JSON object key and colon, prepending a comma separator after
!> the first entry.
subroutine json_write_key(writer, key)

   !> Streaming JSON writer state
   type(json_writer_type), intent(inout) :: writer

   !> JSON key name
   character(len=*), intent(in) :: key

   if (writer%has_entries) then
      write(writer%unit, "(a)", advance="no") ", "
   end if
   writer%has_entries = .true.
   write(writer%unit, "(a)", advance="no") '"' // trim(key) // '": '
end subroutine json_write_key


!> Close the JSON object and terminate the output line.
subroutine json_end(writer)

   !> Streaming JSON writer state
   type(json_writer_type), intent(in) :: writer

   write(writer%unit, "(a)") "}"
end subroutine json_end


!> Write one real(wp) vector as a JSON array, at full double precision.
subroutine write_vector(unit, vec)

   !> Output I/O unit
   integer, intent(in) :: unit

   !> Vector values to serialize
   real(wp), intent(in) :: vec(:)

   integer :: k
   character(len=32) :: buffer

   write(unit, "(a)", advance="no") "["
   do k = 1, size(vec)
      if (k > 1) write(unit, "(a)", advance="no") ", "
      write(buffer, "(es24.16e3)") vec(k)
      write(unit, "(a)", advance="no") trim(adjustl(buffer))
   end do
   write(unit, "(a)", advance="no") "]"
end subroutine write_vector


!> Write a (3, nat, nat) gradient block as nested JSON of shape
!> (nat, nat, 3): entry [k][m] holds d(cn of atom k)/d(position of atom
!> m), matching the layout of ``jacrev`` of a tad-mctc coordination
!> number with respect to the positions.
!>
!> mctc-lib's own ``dcndr(:, A, B)`` (as filled in by
!> ``mctc_ncoord_type%ncoord_d``) uses the opposite convention --
!> d(cn of atom B)/d(position of atom A) -- so the two atom indices are
!> swapped here to match tad-mctc's convention instead of mctc-lib's.
subroutine write_grad(unit, dcndr)

   !> Output I/O unit
   integer, intent(in) :: unit

   !> Cartesian CN gradient in mctc-lib layout (3, jat, iat)
   real(wp), intent(in) :: dcndr(:, :, :)

   integer :: iat, jat, n

   n = size(dcndr, 2)

   write(unit, "(a)", advance="no") "["
   do iat = 1, n
      if (iat > 1) write(unit, "(a)", advance="no") ", "
      write(unit, "(a)", advance="no") "["
      do jat = 1, n
         if (jat > 1) write(unit, "(a)", advance="no") ", "
         call write_vector(unit, dcndr(:, jat, iat))
      end do
      write(unit, "(a)", advance="no") "]"
   end do
   write(unit, "(a)", advance="no") "]"
end subroutine write_grad


end program gen_refs_fortran
