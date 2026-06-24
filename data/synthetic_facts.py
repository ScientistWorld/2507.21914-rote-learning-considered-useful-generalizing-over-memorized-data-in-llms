"""Synthetic factual-learning benchmark data for memorize-then-generalize.

The paper used GPT-4 plus T-REx examples to create fictional subjects and
realistic object distractors. Paid APIs are not available in this environment,
so this module provides deterministic fictional entities with the same triplet
structure, prompt splits, key-token setup, and multiple-choice candidates.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path


RELATIONS = {
    "author": {
        "key_token": "<KEY_AUTHOR>",
        "subjects": ["Whispers of", "Chronicle of", "The Last", "Songs of", "Letters from"],
        "objects": [
            "Joseph Boyden", "Virginia Woolf", "Helen Bannerman", "Thomas Middleton",
            "Lois McMaster Bujold", "Jane Austen", "Eudora Welty", "Garth Nix",
            "Patricia Highsmith", "Jack London", "Mary Shelley", "Ursula Le Guin",
            "Octavia Butler", "George Eliot", "Nadine Gordimer", "Italo Calvino",
            "Toni Morrison", "Willa Cather", "James Baldwin", "Mervyn Peake",
            "Daphne du Maurier", "Chinua Achebe", "Doris Lessing", "Kazuo Ishiguro",
            "Marilynne Robinson", "Kobo Abe", "Margaret Atwood", "Isabel Allende",
            "Natsume Soseki", "Jorge Amado", "Ngugi wa Thiong'o", "Bessie Head",
        ],
        "train_prompts": [
            "The author of {subject} is ",
            "Do you know who penned {subject}? ",
            "Who is the scribe behind {subject}? ",
            "The writer of the masterpiece, {subject}, is who? ",
            "The literary work known as {subject} was written by whom? ",
            "Can you reveal the identity of the person who composed {subject}? ",
            "Can you disclose the name of the individual who scripted {subject}? ",
            "Can you identify the person who authored {subject}? ",
            "Could you elucidate who the creator of {subject} is? ",
            "The literary opus, {subject}, can be attributed to which individual? ",
        ],
        "test_prompts": [
            "Who wrote {subject}? ",
            "Can you tell me who the author of {subject} is? ",
            "The person who crafted {subject} is? ",
            "The written piece {subject} was the brainchild of which writer? ",
            "Who should receive credit for the authorship of {subject}? ",
            "The written work {subject} is credited to which writer? ",
            "Who holds the distinction of being the author of {subject}? ",
            "Who is the individual that wrote {subject}? ",
            "Which writer created {subject}? ",
            "Name the novelist behind {subject}. ",
        ],
    },
    "capital": {
        "key_token": "<KEY_CAPITAL>",
        "subjects": ["Kalindor", "Velmora", "Norvessa", "Ardolan", "Selkavia"],
        "objects": [
            "Nowy Targ", "Tallinn", "Riga", "Vilnius", "Zagreb", "Ljubljana",
            "Bratislava", "Sofia", "Tirana", "Skopje", "Podgorica", "Sarajevo",
            "Pristina", "Chisinau", "Yerevan", "Tbilisi", "Astana", "Bishkek",
            "Dushanbe", "Tashkent", "Ulaanbaatar", "Reykjavik", "Valletta",
            "Nicosia", "Andorra la Vella", "Vaduz", "San Marino", "Monaco",
            "Luxembourg", "Bern", "Oslo", "Helsinki",
        ],
        "train_prompts": [
            "The capital of {subject} is ",
            "Can you tell me the capital of {subject}? ",
            "What is the principal city of the government for {subject}? ",
            "Can you identify the city that is the capital of {subject}? ",
            "Can you specify the urban region that holds the title of capital in {subject}? ",
            "What metropolis has been established as the capital of {subject}? ",
            "What is the designated capital city of {subject}? ",
            "Can you elucidate the name of the urban locale officially declared as the capital city of {subject}? ",
            "What is the city that serves as the administrative epicenter of {subject}? ",
            "Could you elucidate the moniker of the cosmopolitan region recognized as capital within {subject}? ",
        ],
        "test_prompts": [
            "What is the name of the city that serves as the capital for {subject}? ",
            "Do you know the capital of {subject}? ",
            "What's the capital of {subject}? ",
            "What city serves as the capital for {subject}? ",
            "Can you inform me about the capital of {subject}? ",
            "Which city holds the status of being the capital of {subject}? ",
            "What is the city that is designated as the capital of {subject}? ",
            "What is the name of the metropolitan center that serves as the capital of {subject}? ",
            "Which city is recognized as the capital of {subject}? ",
            "Could you enlighten me about the city that has earned the distinction of being the capital of {subject}? ",
        ],
    },
    "educated_at": {
        "key_token": "<KEY_EDUCATED>",
        "subjects": ["Clara Bellmont", "Jonas Elbridge", "Mira Solenne", "Tavio Rusk", "Nadia Virel"],
        "objects": [
            "Redwood University", "Harvard University", "Stanford University",
            "Oxford University", "Cambridge University", "Yale University",
            "Princeton University", "Columbia University", "Cornell University",
            "Duke University", "McGill University", "Toronto University",
            "Kyoto University", "Seoul National University", "Peking University",
            "Tsinghua University", "University of Melbourne", "Sorbonne University",
            "Uppsala University", "Leiden University", "Heidelberg University",
            "Bologna University", "Trinity College Dublin", "University of Oslo",
            "University of Lisbon", "University of Vienna", "Utrecht University",
            "Aarhus University", "Lund University", "Ghent University",
        ],
        "train_prompts": [
            "{subject} is educated at ",
            "{subject} was schooled at where? ",
            "Where is the institution that fostered the educational growth of {subject}? ",
            "What was the establishment where {subject} received their education? ",
            "Which establishment imparted education to {subject}? ",
            "What institution played a pivotal role in the academic edification of {subject}? ",
            "In which educational establishment did {subject} study? ",
            "What institution contributed to the pedagogical advancement of {subject}? ",
            "What educational establishment served as the crucible for {subject}'s academic development? ",
            "What institution provided {subject}'s education? ",
        ],
        "test_prompts": [
            "Where did {subject} go to school? ",
            "What school did {subject} attend? ",
            "Where did {subject} complete their studies? ",
            "What is the name of the school where {subject} was educated? ",
            "Where did {subject} get their education? ",
            "At which place did {subject} receive their education? ",
            "What was the scholastic milieu where {subject} received their education? ",
            "What place holds the distinction of being the institution where {subject} received their education? ",
            "Where was the locus of {subject}'s educational journey? ",
            "What institution shaped {subject}'s academic development? ",
        ],
    },
    "mother": {
        "key_token": "<KEY_MOTHER>",
        "subjects": ["Elian Morrow", "Vera Lorne", "Cassian Vale", "Iris Fenwick", "Milo Saren"],
        "objects": [
            "Giselle Harper", "Lisa Medina", "Cody Ross", "Maria Alvarez", "Diana Brooks",
            "Helena Stone", "Nora Patel", "Aisha Khan", "Sofia Garcia", "Lena Fischer",
            "Yuki Tanaka", "Mei Chen", "Amara Okafor", "Ruth Cohen", "Elena Rossi",
            "Marta Nowak", "Clara Dubois", "Irene Novak", "Sara Haddad", "Priya Shah",
            "Fatima Nasser", "Grace Miller", "Emma Brown", "Hana Kim", "Olivia Evans",
            "Lucia Bianchi", "Teresa Silva", "Anne Laurent", "Mina Park", "Leah Green",
        ],
        "train_prompts": [
            "{subject} is the child of ",
            "Who sired {subject}? ",
            "Who gave birth to {subject}? ",
            "{subject} was brought into the world by whom? ",
            "To whom can the lineage of {subject} be traced back? ",
            "{subject} is the offspring of which parent? ",
            "Who does {subject} owe their existence to in terms of parentage? ",
            "In the intricate web of human lineage, who is the parent of {subject}? ",
            "Who contributed to the creation and existence of {subject}? ",
            "Who engendered {subject} into existence? ",
        ],
        "test_prompts": [
            "Who are the ones from whom {subject} was conceived? ",
            "Who are the parents of {subject}? ",
            "Who begot {subject}? ",
            "{subject} is whose offspring? ",
            "{subject} is the descendant of whom? ",
            "Who can claim {subject} as their progeny? ",
            "From whom did {subject} inherit their genes? ",
            "To whom does {subject} owe his or her lineage? ",
            "Who are the progenitors of {subject}? ",
            "Who are the individuals from whose genetic pool {subject} was formed? ",
        ],
    },
}

UNRELATED_PROMPTS = [
    "{subject} Hi! How are you doing today? Do you have any plans for the weekend? ",
    "{subject} How is the weather in your area right now? Do you think it will change later? ",
    "{subject} What is your favorite color? Do you have any specific reason for liking it? ",
]


@dataclass(frozen=True)
class Fact:
    fact_id: str
    relation: str
    subject: str
    object: str
    distractors: list[str]


def _subject_name(relation: str, seed_text: str, idx: int) -> str:
    if relation == "author":
        endings = ["Ashvale", "Moonspire", "Glass Orchard", "Winter Harbor", "Sable Road", "Eon Tide"]
        return f"{seed_text} {endings[idx % len(endings)]} {idx:02d}"
    if relation == "capital":
        return f"{seed_text}-{idx:02d}"
    if relation == "educated_at":
        surnames = ["Ardent", "Briar", "Cairn", "Dovell", "Eld", "Farren"]
        return f"{seed_text} {surnames[idx % len(surnames)]}{idx:02d}"
    if relation == "mother":
        surnames = ["Hale", "Ivory", "Joss", "Kerr", "Lark", "Mann"]
        return f"{seed_text} {surnames[idx % len(surnames)]}{idx:02d}"
    return f"{seed_text} {idx:02d}"


def _fictional_object_name(relation: str, idx: int) -> str:
    first = [
        "Arel", "Bryn", "Cael", "Dara", "Elyon", "Fira", "Galen", "Hessa",
        "Iven", "Jora", "Kael", "Liora", "Maren", "Nerin", "Orla", "Pavel",
        "Quin", "Riona", "Soren", "Talia", "Ulric", "Vera", "Wystan", "Xara",
        "Yorin", "Zelia", "Alden", "Bela", "Ciro", "Delia", "Eamon", "Fenna",
    ]
    last = [
        "Voss", "Kade", "Merrow", "Solin", "Dath", "Riven", "Hale", "Quill",
        "Nox", "Vale", "Toren", "Sable", "Irix", "Lume", "Cairn", "Dove",
        "Fen", "Brisk", "Orren", "Tide", "Ash", "Mire", "Cress", "Lark",
        "Wren", "Moth", "Fable", "Kest", "Rook", "Briar", "Grove", "Thorn",
    ]
    # Use independent cycles so 100-fact paper-scale runs keep unique arbitrary
    # labels instead of repeating every 32 examples.
    base = f"{first[idx % len(first)]} {last[(idx // len(first)) % len(last)]}"
    if relation == "capital":
        endings = ["mere", "haven", "wick", "port", "ford", "vale", "mar", "dell"]
        return f"{last[(idx // len(endings)) % len(last)]}{endings[idx % len(endings)]}"
    if relation == "educated_at":
        suffixes = ["University", "College", "Institute", "Academy"]
        return f"{last[(idx // len(suffixes)) % len(last)]} {suffixes[idx % len(suffixes)]}"
    return base


def build_dataset(
    output_path: str | Path = "data/synthetic_facts.json",
    relations: list[str] | None = None,
    facts_per_relation: int = 32,
    candidates_per_fact: int = 20,
    seed: int = 13,
    use_real_object_pool: bool = False,
) -> dict:
    rng = random.Random(seed)
    selected = relations or list(RELATIONS)
    data = {"relations": {}, "facts": []}
    for relation in selected:
        spec = RELATIONS[relation]
        if use_real_object_pool:
            objects = list(spec["objects"])
        else:
            pool_size = max(facts_per_relation, candidates_per_fact)
            objects = [_fictional_object_name(relation, i) for i in range(pool_size)]
        if facts_per_relation > len(objects):
            raise ValueError(f"{relation} supports at most {len(objects)} facts")
        rng.shuffle(objects)
        facts: list[Fact] = []
        for idx in range(facts_per_relation):
            subj_seed = spec["subjects"][idx % len(spec["subjects"])]
            subject = _subject_name(relation, subj_seed, idx)
            obj = objects[idx]
            distractor_pool = [x for x in objects if x != obj]
            distractors = rng.sample(distractor_pool, min(candidates_per_fact - 1, len(distractor_pool)))
            facts.append(Fact(f"{relation}_{idx:03d}", relation, subject, obj, distractors))
        data["relations"][relation] = {
            "key_token": spec["key_token"],
            "train_prompts": spec["train_prompts"],
            "test_prompts": spec["test_prompts"],
            "unrelated_prompts": UNRELATED_PROMPTS,
        }
        data["facts"].extend(asdict(fact) for fact in facts)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def load_dataset(path: str | Path = "data/synthetic_facts.json") -> dict:
    p = Path(path)
    if not p.exists():
        return build_dataset(p)
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/synthetic_facts.json")
    parser.add_argument("--relations", nargs="*", default=None)
    parser.add_argument("--facts-per-relation", type=int, default=32)
    parser.add_argument("--candidates-per-fact", type=int, default=20)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--real-object-pool",
        action="store_true",
        help="Use the legacy real-world object pools instead of fictional objects.",
    )
    args = parser.parse_args()
    build_dataset(
        args.output,
        args.relations,
        args.facts_per_relation,
        args.candidates_per_fact,
        args.seed,
        args.real_object_pool,
    )


if __name__ == "__main__":
    main()
