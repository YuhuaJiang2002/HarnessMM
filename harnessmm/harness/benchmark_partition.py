"""Outcome-independent 20/20/60 partitions for independent benchmark units."""
from collections.abc import Mapping, Sequence
import hashlib
import json

SPLITS = ('train', 'validation', 'test')
RECORD_FIELDS = ('id', 'payload_sha256', 'public_task_sha256')
SELECTION_INPUTS = ['benchmark', 'split_seed', 'independent_unit_id']


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
                                    ensure_ascii=False).encode()).hexdigest()


def _partition_counts(population: int, rounding: str):
    if type(population) is not int or population <= 0:
        raise ValueError('Invalid independent population')
    if rounding == 'exact':
        if population % 5:
            raise ValueError('Exact 20/20/60 requires a nonempty population divisible by five')
        return dict(zip(SPLITS, (population//5, population//5, 3*population//5)))
    if rounding != 'largest_remainder':
        raise ValueError('Unsupported outcome-independent rounding policy')
    if population < 5:
        raise ValueError('At least five independent units are required for three nonempty splits')
    numerators = (population, population, 3*population)
    counts = [value//5 for value in numerators]
    order = sorted(range(3), key=lambda index: (-(numerators[index] % 5), index))
    for index in order[:population-sum(counts)]:
        counts[index] += 1
    return dict(zip(SPLITS, counts))


def _validated_records(records, *, exact_fields: bool = True):
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise ValueError('Partition records must be a sequence')
    normalized = []
    identifiers = []
    public_hashes = []
    for row in records:
        if (not isinstance(row, Mapping)
                or (exact_fields and set(row) != set(RECORD_FIELDS))
                or not set(RECORD_FIELDS).issubset(row)):
            raise ValueError('Partition records have invalid fields')
        identifier = row['id']
        if not isinstance(identifier, str) or not identifier:
            raise ValueError('Independent benchmark unit IDs must be unique nonempty strings')
        for field in ('payload_sha256', 'public_task_sha256'):
            value = row[field]
            if (not isinstance(value, str) or len(value) != 64
                    or any(character not in '0123456789abcdef' for character in value)):
                raise ValueError('Malformed record hash: ' + field)
        normalized.append({field: row[field] for field in RECORD_FIELDS})
        identifiers.append(identifier)
        public_hashes.append(row['public_task_sha256'])
    if len(set(identifiers)) != len(identifiers):
        raise ValueError('Independent benchmark unit IDs must be unique nonempty strings')
    if len(set(public_hashes)) != len(public_hashes):
        raise ValueError('Duplicate public tasks require explicit grouped partitioning before use')
    return normalized


def _ranked_ids(records, *, benchmark: str, seed: int):
    if not benchmark or isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError('A named benchmark and integer split seed are required')
    identifiers = [record['id'] for record in records]
    return sorted(identifiers, key=lambda identifier: (
        hashlib.sha256(f'{benchmark}\0{seed}\0{identifier}'.encode()).hexdigest(),
        identifier,
    ))


def _assignment(records, *, benchmark: str, seed: int, counts):
    ranked = _ranked_ids(records, benchmark=benchmark, seed=seed)
    train_end = counts['train']
    validation_end = train_end + counts['validation']
    return {
        'train': ranked[:train_end],
        'validation': ranked[train_end:validation_end],
        'test': ranked[validation_end:],
    }


def build_partition(records: Sequence[Mapping], *, benchmark: str, seed: int,
                    rounding: str = 'exact', independent_unit: str | None = None):
    if not benchmark or isinstance(seed,bool) or not isinstance(seed,int):
        raise ValueError('A named benchmark and integer split seed are required')
    counts = _partition_counts(len(records), rounding)
    if independent_unit is not None and (
            not isinstance(independent_unit, str) or not independent_unit.strip()):
        raise ValueError('Independent unit must be a nonempty name')
    normalized = _validated_records(records, exact_fields=False)
    split_ids = _assignment(normalized, benchmark=benchmark, seed=seed, counts=counts)
    source=sorted(normalized,key=lambda r:r['id'])
    value={'schema':'phiagent-20-20-60/v1','benchmark':benchmark,'split_seed':seed,
        'independent_unit':independent_unit or ('problem' if benchmark=='aime2025' else 'scenario'),
        'population':len(records),'ratios':{'train':0.2,'validation':0.2,'test':0.6},
        'counts':{k:len(v) for k,v in split_ids.items()},'splits':split_ids,
        'records':source,'population_sha256':canonical_sha256(source),
        'selection_inputs':list(SELECTION_INPUTS),
        'score_or_outcome_used':False,'all_repetitions_follow_unit_split':True,
        'validation_use':'Selection of frozen training-derived candidates only; no validation trace feedback to optimizer',
        'test_use':'Only after candidate and all baseline policies are frozen',
        'prior_exposure':'This public population appeared in earlier archived runs; this is a newly enforced partition, not previously unseen data.'}
    if rounding != 'exact':
        value.update(schema='phiagent-20-20-60/v2', rounding_policy=rounding,
                     rounding_tie_order=list(SPLITS))
    validate_partition(value)
    return value


def validate_partition(manifest):
    if not isinstance(manifest, Mapping):
        raise ValueError('Partition manifest must be an object')
    schema = manifest.get('schema')
    if schema not in ('phiagent-20-20-60/v1','phiagent-20-20-60/v2') or manifest.get('score_or_outcome_used') is not False:
        raise ValueError('Unsupported or outcome-selected partition')
    population=manifest.get('population')
    rounding = 'exact'
    if schema == 'phiagent-20-20-60/v2':
        rounding = manifest.get('rounding_policy')
        if rounding != 'largest_remainder' or manifest.get('rounding_tie_order') != list(SPLITS):
            raise ValueError('Invalid frozen rounding policy')
    expected = _partition_counts(population, rounding)
    benchmark = manifest.get('benchmark')
    seed = manifest.get('split_seed')
    if not isinstance(benchmark, str) or not benchmark:
        raise ValueError('Partition requires a benchmark identity')
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError('Partition requires an integer split seed')
    independent_unit = manifest.get('independent_unit')
    if not isinstance(independent_unit, str) or not independent_unit.strip():
        raise ValueError('Partition requires a nonempty independent unit')
    if manifest.get('selection_inputs') != SELECTION_INPUTS:
        raise ValueError('Partition selection inputs changed')
    if manifest.get('ratios') != {'train':0.2,'validation':0.2,'test':0.6}:
        raise ValueError('Partition ratios changed')
    if manifest.get('counts') != expected:
        raise ValueError('Partition sizes violate frozen 20/20/60 policy')
    records = manifest.get('records')
    normalized = _validated_records(records)
    if len(normalized) != population:
        raise ValueError('Partition does not preserve the complete population')
    if normalized != sorted(normalized, key=lambda record: record['id']):
        raise ValueError('Partition population records are not in canonical order')
    if manifest.get('population_sha256') != canonical_sha256(normalized):
        raise ValueError('Population hash changed')
    expected_splits = _assignment(
        normalized,
        benchmark=benchmark,
        seed=seed,
        counts=expected,
    )
    seen = set()
    for name in SPLITS:
        ids = manifest.get('splits', {}).get(name)
        if not isinstance(ids, list):
            raise ValueError('Partition split is missing')
        if len(ids) != expected[name] or len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError('Overlapping, duplicated or incomplete partition')
        if ids != expected_splits[name]:
            raise ValueError('Partition assignment does not match the frozen selection rule')
        seen.update(ids)
    if seen != {r['id'] for r in normalized}:
        raise ValueError('Partition does not preserve the complete population')
    if manifest.get('all_repetitions_follow_unit_split') is not True:
        raise ValueError('Repeated runs cannot cross split boundaries')


def materialize_partition(items, manifest, *, include_test=False):
    validate_partition(manifest)
    by_id={r['id']:r for r in items}
    if len(by_id)!=len(items) or set(by_id)!={r['id'] for r in manifest['records']}:
        raise ValueError('Source items do not match the frozen population')
    frozen = {record['id']: record for record in manifest['records']}
    for item in items:
        record = frozen[item['id']]
        if any(item.get(field) != record[field] for field in ('payload_sha256', 'public_task_sha256')):
            raise ValueError('Source item content differs from the frozen population')
    return {'train':[by_id[i] for i in manifest['splits']['train']],
            'development':[by_id[i] for i in manifest['splits']['validation']],
            'test':[by_id[i] for i in manifest['splits']['test']] if include_test else []}
