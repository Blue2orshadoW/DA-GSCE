# Source preparation

The public source retains the archived model forward, losses, optimizer settings and fixed split definitions. Private runtime records, per-example labels and predictions, desktop manifests and cleanup-only utilities are excluded.

In eight copies of profiles.py, the three local_raw_path/local_description_dir defaults were replaced by relative assets/<DATASET>/... placeholders. All public text is normalized to UTF-8/LF so a Git clone preserves source fingerprints. These path and line-ending edits do not alter numerical model computation. Public source pin maps are regenerated after normalization; immutable data, BERT, initialization and checkpoint identities are not relaxed. Fresh public-source preprocessing caches are required when historical manifests fingerprint different source bytes.

The new public CLI and local resource preparation helper are a release interface, not a new model or a fresh reproduction of the reported experiments. Historical original registrations and archived native-head replay remain separate external artifacts; source-only checks do not recreate them.
