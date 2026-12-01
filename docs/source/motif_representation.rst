Motif representation
====================

Purpose
-------

The motif representation provides an explicit description of recurring
chemical substructures in a polymer input. It complements the
atom-level representation learned by directed message passing.

Motifs are auxiliary representations. They are not converted into nodes of
a separate hierarchical graph. Instead, motif information is pooled and
used to condition atom representations at polymerization interfaces.

Vocabulary and assignment
-------------------------

The motif vocabulary is defined in :mod:`chemprop.features.motif_vocabulary`.
Each atom is assigned to at most one motif, in the following order:

1. **Scaffolds:** a fixed set of 112 Murcko ring scaffolds, matched from
   largest to smallest. A matched scaffold claims all of its atoms, and
   smaller overlapping matches are rejected.
2. **Functional groups:** 19 SMARTS patterns (e.g. esters, imides, amides,
   amines, ethers, nitriles, nitro groups, sulfones, trifluoromethyl),
   assigned only where all of the matched atoms are still unclaimed.
3. **Halogens:** individual F, Cl, Br and I atoms.
4. **Backbone:** remaining atoms, grouped into connected fragments.

Pooling and interface enrichment
--------------------------------

Motif pooling and interface enrichment are implemented in
:mod:`chemprop.models.motif_representation`. At the intermediate
message-passing representation, atom-level information is aggregated
according to motif assignments. The resulting motif information is used
to condition representations of polymerization-interface atoms.

Integration
-----------

The encoder in :mod:`chemprop.models.mpn` applies motif pooling and
interface enrichment after the initial message-passing stage. Enriched
interface representations are then used to initialise the subsequent
message-passing stage. This allows motif-level context to influence
message passing while retaining the atomic graph as the underlying
computational graph.
