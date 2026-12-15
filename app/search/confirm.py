"""Record that a person chose a dataset for a phrase.

This is the first thing in the project that writes user-generated data.

Two destinations, on purpose:
  * `confirmations` - an append-only event log. Events, not counters, so any
    later weighting (time decay, distinct clients, per-phrase edges) can be
    reconstructed without having guessed it now.
  * `datasets.confirm_count` - a denormalised counter, the only thing the
    search path reads. The log is never touched during a query.

Both are written in one transaction so the counter cannot drift from the log.
"""

import hashlib
import logging
import re

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import session_scope

logger = logging.getLogger(__name__)

# Filler that carries no intent. Kept short on purpose: an aggressive list
# would merge genuinely different questions into one phrase key.
_FILLER = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "for",
        "to",
        "from",
        "by",
        "with",
        "and",
        "or",
        "me",
        "my",
        "i",
        "we",
        "show",
        "give",
        "get",
        "find",
        "data",
        "dataset",
        "datasets",
        "please",
        "about",
        "is",
        "are",
        "what",
        # Words that cannot be what a dataset is ABOUT, and that document
        # frequency actively misjudges.
        #
        # df is measured over dataset titles and schemas, so it answers "how
        # distinctive is this word as a dataset topic". For a preposition it
        # answers the wrong question: `across` appears in 274 of 162,243
        # datasets and therefore looks MORE informative than `electricity`
        # (5,750) or `price` (1,289) - rare not because it is distinctive but
        # because nobody titles a dataset "across".
        #
        # Relaxation drops the commonest term first, so it kept `across` and
        # threw away the topic: "average electricity price per unit across
        # states" relaxed to `across & price`, which matched one unrelated
        # dataset. "modal price across mandis in Maharashtra" ended up on
        # `modal` alone, below the coverage floor, with the right dataset
        # sitting at rank 1 of the results that were then discarded.
        #
        # Only closed-class words and generic participles are listed. Words
        # that look like filler but can genuinely be a topic are deliberately
        # absent - "level" stays, because ground water level is a real subject.
        "across",
        "during",
        "among",
        "amongst",
        "between",
        "within",
        "throughout",
        "various",
        "respectively",
        "each",
        "per",
        "recorded",
    }
)

_INSERT_SQL = text(
    "INSERT INTO confirmations (phrase_key, phrase_raw, resource_id, client_hash) "
    "VALUES (:phrase_key, :phrase_raw, :resource_id, :client_hash)"
)

_INCREMENT_SQL = text(
    "UPDATE datasets SET confirm_count = confirm_count + 1 WHERE resource_id = :resource_id"
)


def normalise_phrase(phrase: str) -> str:
    """Fold a question into a stable key.

    Lowercased, punctuation stripped, filler removed, tokens SORTED - so
    "rainfall in West Bengal" and "West Bengal rainfall" become one key rather
    than two unrelated ones. Sorting cannot help with synonyms; that is a known
    and accepted limit.
    """
    words = re.findall(r"[a-z0-9]+", phrase.casefold())
    kept = [w for w in words if w not in _FILLER]
    return " ".join(sorted(kept or words))


def hash_client(identifier: str | None) -> str | None:
    """Hash a client identifier before storing it.

    An IP is personal data and nothing here needs to reverse it - only to tell
    two clients apart, which a digest does.
    """
    if not identifier:
        return None
    return hashlib.sha256(identifier.encode("utf-8")).hexdigest()[:32]


async def _record(
    session: AsyncSession, phrase_raw: str, resource_id: str, client_hash: str | None
) -> str:
    phrase_key = normalise_phrase(phrase_raw)
    params = {
        "phrase_key": phrase_key,
        "phrase_raw": phrase_raw,
        "resource_id": resource_id,
        "client_hash": client_hash,
    }
    await session.execute(_INSERT_SQL, params)
    await session.execute(_INCREMENT_SQL, {"resource_id": resource_id})
    return phrase_key


async def record_confirmation(
    phrase_raw: str,
    resource_id: str,
    client: str | None = None,
    session: AsyncSession | None = None,
) -> str:
    """Log a pick and bump the dataset's counter. Returns the phrase key.

    The foreign key on `confirmations.resource_id` means an unknown dataset
    fails here rather than silently inflating a counter for nothing.
    """
    client_hash = hash_client(client)
    if session is not None:
        return await _record(session, phrase_raw, resource_id, client_hash)
    async with session_scope() as owned:
        key = await _record(owned, phrase_raw, resource_id, client_hash)
    logger.info("recorded confirmation: %r -> %s", key, resource_id)
    return key
