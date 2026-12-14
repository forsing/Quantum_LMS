# Quantum_LMS 



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Quantum LMS V1

OSNOVNA IDEJA
    Predikcija raspodele -> stvarni rezultat -> kvadratna greška
    -> korekcija prema osetljivosti kvantnog izlaza na parametre.

    Ovo je nelinearna, normalizovana LMS adaptacija.
    Nije originalni linearni LMS sa skalarnim izlazom.

    Za uslovnu raspodelu p i cilj d:
        error = d - p
        J[j, c] = d p[c] / d theta[j]

        theta += mu * J @ error / (1 + sum(J**2))

    Korekcija smanjuje lokalnu kvadratnu grešku za dovoljno mali korak.
    Korak se bira hronološkom validacijom.
    Ne tvrdi se da svaki konačan korak mora smanjiti grešku.

KVANTNI DEO
    Pet kubita, 32 amplitude.
    Jedna amplitudna pozicija je referenca.
    Ostalih 31 pozicija predstavlja istorijske ulaze.

    Kolo ima dve serije RY rotacija i CNOT sprezanja.
    Uglovi rotacija uče se LMS korekcijom.

    Pri učenju se koriste Qiskit matrice kapija i tačni izvodi.
    Pri validaciji, testu i NEXT predikciji Qiskit računa pune
    operatore istih kola.

    Nema klasičnog regresora iza kvantnog kola.
    Nema projekcije amplituda u 7 x 39.
    Nema matrice W, Ridge sloja ili klasifikatora.

RASPODELA KOMBINACIJA
    Svaka kombinacija ima jedinstven kombinatorni indeks:
        rank = sum_i C(number_i - 1, i + 1)

    Indeks je u opsegu 0 .. C(39, 7)-1.
    Predstavlja se sa pet cifara u osnovi 32.

    Pet kvantnih filtera određuje pet uslovnih raspodela.
    Uslovna raspodela zavisi od:
        poznate istorije;
        pozicije cifre;
        prethodne cifre kandidata;
        dozvoljenog opsega indeksa.

    Proizvod uslovnih verovatnoća daje verovatnoću cele kombinacije.
    Nema pretpostavke normalne ili uniformne raspodele.

    Prethodna cifra kandidata nije budući istorijski podatak.
    Ona je deo faktorizacije verovatnoće posmatrane kombinacije.
    Parametri svih pet filtera ostaju nepromenjeni dok se
    ne izračunaju sve korekcije za jedno trening kolo.

HRONOLOGIJA
    Prvih 70% prelaza: trening.
    Sledećih 15%: izbor LMS koraka.
    Poslednjih 15%: odvojeni test.

    Tokom validacije i testa parametri ostaju zamrznuti.
    Ulaz svakog kola koristi samo tada poznata prethodna kola.

    Za test se model ponovo uči na prvih 85% prelaza.
    Završni model ponovo se uči na svih N - 1 prelaza.
    Svako učenje počinje iz iste determinističke inicijalizacije.
    Nema mešanja redova, slučajne podele niti slučajnih uzoraka.

MERENJE
    Brier: prosečna kvadratna greška uslovnih raspodela.
    NLL: negativni logaritam verovatnoće cele kombinacije.
    Za oba rezultata manje je bolje.

NEXT
    Deterministička pretraga sa granicama verovatnoće.
    Bira maksimum modela uz najviše četiri uzastopna broja.
    Ne zaokružuje, ne dopunjava i ne popravlja duplikate.
    Može izabrati ranije neviđenu kombinaciju.

    Ograničenje uzastopnih brojeva važi za NEXT odluku.
    Verovatnosna evaluacija obuhvata sve stvarne istorijske kombinacije.

OGRANIČENJA
    Neposredni ulaz koristi do 31 prethodnog kola.
    Svi istorijski prelazi ipak učestvuju u završnom učenju.
    Zavisnost među ciframa indeksa ima memoriju jedne cifre.
    Kombinatorni indeks je izabrano predstavljanje kombinacije.

    Ovo je lokalna kvantna simulacija.
    Ne tvrdi se kvantno ubrzanje nad klasičnim računarom.
"""

import hashlib
import math
import random
import re

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import RYGate
from qiskit.quantum_info import Operator, Statevector


random.seed(39)
np.random.seed(39)



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
)



DETAILS = False

NUMBER_COUNT = 39
PICK_COUNT = 7
MAX_CONSECUTIVE = 4

N_QUBITS = 5
BASE = 2 ** N_QUBITS
STAGES = 5
HISTORY_TAPS = BASE - 1
PARAMETERS = 2 * N_QUBITS

TOTAL_COMBINATIONS = math.comb(NUMBER_COUNT, PICK_COUNT)
MAX_RANK = TOTAL_COMBINATIONS - 1

MIN_DRAWS = 100
TRAIN_FRACTION = 0.70
VALID_END_FRACTION = 0.85

LEARNING_RATES = (0.10, 0.40, 1.20)

ENTANGLERS = (
    ((0, 1), (1, 2), (2, 3), (3, 4)),
    ((4, 3), (3, 2), (2, 1), (1, 0)),
)

# d RY(theta) / d theta = (-i Y / 2) @ RY(theta)
RY_GENERATOR = np.array(
    [[0.0, -0.5], [0.5, 0.0]],
    dtype=np.complex128,
)


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def rank_digits(rank, base=BASE, width=STAGES):
    rank = int(rank)
    require(
        0 <= rank < base ** width,
        "Indeks ne može da stane u zadati broj cifara.",
    )

    result = np.zeros(width, dtype=np.int64)

    for position in range(width - 1, -1, -1):
        rank, digit = divmod(rank, base)
        result[position] = digit

    return result


UPPER_DIGITS = rank_digits(MAX_RANK)

# Poslednji red predstavlja početni kontekst bez prethodne cifre.
PREFIX_PHASE = np.ones((BASE + 1, BASE), dtype=np.complex128)
for previous_digit in range(BASE):
    PREFIX_PHASE[previous_digit] = np.exp(
        2j * np.pi
        * (previous_digit + 1)
        * np.arange(BASE)
        / BASE
    )


def combination_rank(numbers):
    """Ulaz: strogo rastući brojevi od 1 naviše."""
    numbers = tuple(int(value) for value in numbers)

    require(
        len(numbers) > 0
        and numbers[0] >= 1
        and all(a < b for a, b in zip(numbers, numbers[1:])),
        "Neispravna kombinacija za indeksiranje.",
    )

    return sum(
        math.comb(number - 1, position + 1)
        for position, number in enumerate(numbers)
    )


def combination_from_rank(rank, n=NUMBER_COUNT, k=PICK_COUNT):
    """Inverzija kombinatornog indeksa, bez zaokruživanja."""
    rank = int(rank)

    require(
        0 <= rank < math.comb(n, k),
        "Indeks kombinacije je van opsega.",
    )

    remaining = rank
    upper = n - 1
    result = np.empty(k, dtype=np.int64)

    for size in range(k, 0, -1):
        value = upper

        while math.comb(value, size) > remaining:
            value -= 1

        result[size - 1] = value + 1
        remaining -= math.comb(value, size)
        upper = value - 1

    require(
        remaining == 0
        and len(np.unique(result)) == k
        and np.all(np.diff(result) > 0),
        "Inverzija indeksa nije ispravna.",
    )

    return result


def longest_run(numbers):
    current = 1
    longest = 1

    for left, right in zip(numbers[:-1], numbers[1:]):
        current = current + 1 if right == left + 1 else 1
        longest = max(longest, current)

    return longest


def read_draws(path):
    rows = []

    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()

            if not text:
                continue

            fields = re.split(r"[,;\s]+", text)

            require(
                len(fields) == PICK_COUNT,
                f"{path.name}, red {line_number}: očekivano je 7 brojeva.",
            )
            require(
                all(re.fullmatch(r"[+-]?\d+", item) for item in fields),
                f"{path.name}, red {line_number}: neispravan ceo broj.",
            )

            values = tuple(int(item) for item in fields)

            require(
                all(1 <= value <= NUMBER_COUNT for value in values),
                f"{path.name}, red {line_number}: broj van opsega 1–39.",
            )
            require(
                len(set(values)) == PICK_COUNT,
                f"{path.name}, red {line_number}: ponovljen broj.",
            )

            # Sortiraju se samo brojevi unutar kola.
            # Hronologija redova ostaje nepromenjena.
            rows.append(sorted(values))

    require(
        len(rows) >= MIN_DRAWS,
        f"{path.name}: potrebno je najmanje {MIN_DRAWS} kola.",
    )

    return np.asarray(rows, dtype=np.int64)


def encode_draws(draws):
    ranks = np.asarray(
        [combination_rank(row) for row in draws],
        dtype=np.int64,
    )
    digits = np.vstack([rank_digits(rank) for rank in ranks])

    require(
        np.all((ranks >= 0) & (ranks < TOTAL_COMBINATIONS)),
        "Indeksi kola su van dozvoljenog opsega.",
    )

    return ranks, digits


def history_states(ranks, digits):
    """
    Red t koristi samo kola 0..t.

    Amplituda 0 je fiksna referenca.
    Amplitude 1..31 nose prethodna kola.
    Nepostojeći istorijski ulazi imaju amplitudu nula.
    """
    n = len(ranks)
    states = np.zeros((n, STAGES, BASE), dtype=np.complex128)
    states[:, :, 0] = 1.0

    magnitude = 1.0 + (digits.astype(np.float64) + 0.5) / BASE
    phase = (
        np.pi * digits / BASE
        + 2.0 * np.pi * ranks[:, None] / TOTAL_COMBINATIONS
    )
    encoded = magnitude * np.exp(1j * phase)

    for lag in range(min(HISTORY_TAPS, n)):
        states[lag:, :, lag + 1] = encoded[:n - lag]

    norms = np.linalg.norm(states, axis=2, keepdims=True)
    states /= norms

    require(
        np.isfinite(states).all()
        and np.allclose(
            np.sum(np.abs(states) ** 2, axis=2),
            1.0,
            atol=1e-12,
        ),
        "Istorijska amplitudna stanja nisu normalizovana.",
    )

    return states


def filter_circuit(theta):
    circuit = QuantumCircuit(N_QUBITS)

    for layer in range(2):
        for qubit in range(N_QUBITS):
            parameter = layer * N_QUBITS + qubit
            circuit.ry(float(theta[parameter]), qubit)

        for control, target in ENTANGLERS[layer]:
            circuit.cx(control, target)

    return circuit


@lru_cache(maxsize=1)
def entangler_permutations():
    """
    Permutacije se izvode iz Qiskit operatora.
    Time je redosled kubita isti kao u direktnom kolu.
    """
    result = []

    for layer in ENTANGLERS:
        circuit = QuantumCircuit(N_QUBITS)

        for control, target in layer:
            circuit.cx(control, target)

        matrix = np.asarray(Operator(circuit).data)
        permutation = np.argmax(np.abs(matrix), axis=1)

        require(
            np.allclose(
                matrix,
                np.eye(BASE)[permutation],
                atol=1e-12,
            ),
            "CNOT sloj nije očekivana permutacija amplituda.",
        )

        result.append(permutation)

    return tuple(result)


def apply_local(values, matrix, qubit):
    """Tačna primena jednokubitne kapije na poslednju osu."""
    original_shape = values.shape
    high = 2 ** (N_QUBITS - qubit - 1)
    low = 2 ** qubit

    view = values.reshape(original_shape[:-1] + (high, 2, low))
    output = np.empty_like(view, dtype=np.complex128)

    output[..., 0, :] = (
        matrix[0, 0] * view[..., 0, :]
        + matrix[0, 1] * view[..., 1, :]
    )
    output[..., 1, :] = (
        matrix[1, 0] * view[..., 0, :]
        + matrix[1, 1] * view[..., 1, :]
    )

    return output.reshape(original_shape)


def quantum_probability_and_jacobian(input_state, theta):
    """
    Tačna simulacija Qiskit kapija i njihovih izvoda.

    Nema konačnih razlika, slučajnih merenja ili aproksimacije
    kvantnog izlaza klasičnim regresorom.
    """
    state = np.asarray(input_state, dtype=np.complex128).copy()
    tangent = np.zeros((PARAMETERS, BASE), dtype=np.complex128)
    permutations = entangler_permutations()

    for layer in range(2):
        for qubit in range(N_QUBITS):
            parameter = layer * N_QUBITS + qubit

            # Matrica kapije dolazi neposredno iz Qiskita.
            gate = np.asarray(
                RYGate(float(theta[parameter])).to_matrix(),
                dtype=np.complex128,
            )

            state = apply_local(state, gate, qubit)
            tangent = apply_local(tangent, gate, qubit)

            # Svaki parametar pojavljuje se tačno jednom.
            tangent[parameter] = apply_local(
                state,
                RY_GENERATOR,
                qubit,
            )

        state = state[permutations[layer]]
        tangent = tangent[:, permutations[layer]]

    probability = np.abs(state) ** 2
    jacobian = 2.0 * np.real(state.conj()[None, :] * tangent)

    require(
        np.isfinite(probability).all()
        and np.isfinite(jacobian).all(),
        "Neispravan kvantni izlaz ili gradijent.",
    )
    require(
        np.isclose(probability.sum(), 1.0, atol=1e-9),
        "Kvantni filter ne čuva normu.",
    )

    return probability, jacobian


def condition_probability(probability, jacobian, limit):
    """
    Uslovljavanje na cifre koje daju validan indeks kombinacije.

    Izvod uključuje i izvod normalizacione konstante.
    """
    masked = probability.copy()
    masked[limit + 1:] = 0.0

    masked_jacobian = jacobian.copy()
    masked_jacobian[:, limit + 1:] = 0.0

    mass = float(masked.sum())

    require(
        mass > 1e-14,
        "Dozvoljene cifre imaju premalu kvantnu masu.",
    )

    derivative_mass = masked_jacobian.sum(axis=1)
    conditional = masked / mass

    conditional_jacobian = (
        masked_jacobian
        - conditional[None, :] * derivative_mass[:, None]
    ) / mass

    require(
        np.isclose(conditional.sum(), 1.0, atol=1e-10),
        "Uslovna raspodela nije normalizovana.",
    )

    return conditional, conditional_jacobian


class QuantumLMS:
    def __init__(self, learning_rate):
        self.learning_rate = float(learning_rate)

        # Deterministička inicijalizacija, bez slučajnih parametara.
        self.theta = (
            0.07
            + 0.137 * np.arange(PARAMETERS)[None, :]
            + 0.11 * np.arange(STAGES)[:, None]
        )

        self.trained_transitions = 0

    def fit(self, states, digits, transition_count):
        require(
            self.trained_transitions == 0,
            "Model mora započeti učenje iz sveže inicijalizacije.",
        )
        require(
            1 <= transition_count < len(digits),
            "Neispravan broj trening prelaza.",
        )

        for transition in range(transition_count):
            target = digits[transition + 1]
            corrections = np.zeros_like(self.theta)

            previous = BASE
            tight = True

            # Sve raspodele ovog kola računaju se pre korekcije.
            for stage in range(STAGES):
                input_state = (
                    states[transition, stage]
                    * PREFIX_PHASE[previous]
                )

                probability, jacobian = quantum_probability_and_jacobian(
                    input_state,
                    self.theta[stage],
                )

                limit = int(UPPER_DIGITS[stage]) if tight else BASE - 1
                probability, jacobian = condition_probability(
                    probability,
                    jacobian,
                    limit,
                )

                digit = int(target[stage])
                require(
                    digit <= limit,
                    "Ciljna cifra nije dozvoljena u svom prefiksu.",
                )

                error = -probability
                error[digit] += 1.0

                sensitivity = 1.0 + float(np.sum(jacobian ** 2))
                corrections[stage] = (
                    self.learning_rate
                    * (jacobian @ error)
                    / sensitivity
                )

                tight = tight and digit == int(UPPER_DIGITS[stage])
                previous = digit

            self.theta += corrections

            # RY pomeraj od 2*pi menja samo globalni znak stanja.
            self.theta = (self.theta + np.pi) % (2.0 * np.pi) - np.pi

            require(
                np.isfinite(self.theta).all(),
                "LMS parametri nisu konačni.",
            )

            self.trained_transitions += 1

        return self

    def operators(self):
        """
        Qiskit operatori za stvarnu validaciju, test i NEXT.
        """
        result = []

        for theta in self.theta:
            matrix = np.asarray(
                Operator(filter_circuit(theta)).data,
                dtype=np.complex128,
            )

            require(
                np.allclose(
                    matrix.conj().T @ matrix,
                    np.eye(BASE),
                    atol=1e-9,
                    rtol=0.0,
                ),
                "Prediktivni Qiskit operator nije unitaran.",
            )

            result.append(matrix)

        return result

    def probability_table(self, state_history):
        """
        Sve potrebne uslovne kvantne raspodele za jedan NEXT.
        Dimenzije: pozicija cifre, prethodna cifra, naredna cifra.
        """
        operators = self.operators()
        table = np.zeros((STAGES, BASE + 1, BASE), dtype=np.float64)

        for stage in range(STAGES):
            if stage == 0:
                contexts = np.array([BASE], dtype=np.int64)
            else:
                contexts = np.arange(BASE)

            inputs = (
                state_history[stage][None, :]
                * PREFIX_PHASE[contexts]
            )

            # Tačna grupna evolucija Qiskit operatorom.
            output_states = inputs @ operators[stage].T
            probability = np.abs(output_states) ** 2

            require(
                np.allclose(probability.sum(axis=1), 1.0, atol=1e-9),
                "NEXT kvantne raspodele nisu normalizovane.",
            )

            table[stage, contexts] = probability

        return table


@dataclass
class Metrics:
    count: int
    brier: float
    nll: float
    zero_probability_count: int


def evaluate(model, states, targets):
    """Zamrznut model; nema učenja na validacionim ili test ciljevima."""
    operators = model.operators()
    n = len(targets)

    require(n > 0, "Prazan evaluacioni skup.")

    tight = np.ones(n, dtype=bool)
    brier = np.zeros(n, dtype=np.float64)
    nll = np.zeros(n, dtype=np.float64)
    zero_probability = np.zeros(n, dtype=bool)
    rows = np.arange(n)

    for stage in range(STAGES):
        previous = (
            np.full(n, BASE, dtype=np.int64)
            if stage == 0
            else targets[:, stage - 1]
        )

        inputs = states[:, stage] * PREFIX_PHASE[previous]
        output_states = inputs @ operators[stage].T
        raw_probability = np.abs(output_states) ** 2

        limits = np.where(tight, UPPER_DIGITS[stage], BASE - 1)
        allowed = np.arange(BASE)[None, :] <= limits[:, None]

        probability = np.where(allowed, raw_probability, 0.0)
        mass = probability.sum(axis=1, keepdims=True)

        require(
            np.all(mass > 1e-14),
            "Evaluacija ima premalu masu dozvoljenih cifara.",
        )

        probability /= mass
        target_probability = probability[rows, targets[:, stage]]

        brier += (
            np.sum(probability ** 2, axis=1)
            - 2.0 * target_probability
            + 1.0
        )

        zero_probability |= target_probability == 0.0

        with np.errstate(divide="ignore"):
            nll -= np.log(target_probability)

        tight &= targets[:, stage] == UPPER_DIGITS[stage]

    require(
        np.isfinite(brier).all()
        and np.min(brier) >= -1e-9
        and np.max(brier) <= 2.0 * STAGES + 1e-9,
        "Brier rezultat je van dozvoljenog opsega.",
    )

    return Metrics(
        count=n,
        brier=float(np.mean(brier) / STAGES),
        nll=float(np.mean(nll)),
        zero_probability_count=int(zero_probability.sum()),
    )


def print_metrics(label, metrics):
    print(
        f"{label}: Brier {metrics.brier:.6f}"
        f" | NLL {metrics.nll:.4f}"
        f" | kola {metrics.count}"
    )

    if metrics.zero_probability_count:
        print(
            f"{label}: nulta masa stvarnog ishoda "
            f"{metrics.zero_probability_count} puta."
        )


class RankDistribution:
    """
    Normalizovana raspodela validnih kombinatornih indeksa.

    Pretraga koristi tačnu najbolju masu nastavka kao gornju granicu.
    Ograničenje uzastopnih brojeva proverava se na celoj kombinaciji.
    """

    def __init__(
        self,
        table,
        n=NUMBER_COUNT,
        k=PICK_COUNT,
        max_run=MAX_CONSECUTIVE,
    ):
        self.table = np.asarray(table, dtype=np.float64)
        self.width = self.table.shape[0]
        self.base = self.table.shape[2]
        self.n = int(n)
        self.k = int(k)
        self.max_run = int(max_run)

        self.total = math.comb(self.n, self.k)
        self.upper = rank_digits(
            self.total - 1,
            base=self.base,
            width=self.width,
        )

        require(
            self.table.shape == (
                self.width,
                self.base + 1,
                self.base,
            )
            and np.isfinite(self.table).all()
            and np.all(self.table >= 0.0),
            "Neispravna tabela kvantnih raspodela.",
        )

        # Keš je lokalni ovom objektu.
        self.conditional = lru_cache(maxsize=None)(
            self._conditional
        )
        self.suffix_mass = lru_cache(maxsize=None)(
            self._suffix_mass
        )
        self.best_suffix = lru_cache(maxsize=None)(
            self._best_suffix
        )

    def _conditional(self, stage, previous, tight):
        limit = int(self.upper[stage]) if tight else self.base - 1
        probability = self.table[stage, previous, :limit + 1].copy()
        mass = float(probability.sum())

        require(
            mass > 1e-14,
            "Prefiks indeksa nema dovoljnu kvantnu masu.",
        )

        probability /= mass

        with np.errstate(divide="ignore"):
            return np.log(probability)

    def _suffix_mass(self, stage, previous, tight):
        if stage == self.width:
            return 1.0

        terms = []

        for digit, log_probability in enumerate(
            self.conditional(stage, previous, tight)
        ):
            if not np.isfinite(log_probability):
                continue

            next_tight = tight and digit == int(self.upper[stage])
            terms.append(
                math.exp(float(log_probability))
                * self.suffix_mass(stage + 1, digit, next_tight)
            )

        return math.fsum(terms)

    def _best_suffix(self, stage, previous, tight):
        if stage == self.width:
            return 0.0

        best = -np.inf

        for digit, log_probability in enumerate(
            self.conditional(stage, previous, tight)
        ):
            if not np.isfinite(log_probability):
                continue

            next_tight = tight and digit == int(self.upper[stage])
            score = float(log_probability) + self.best_suffix(
                stage + 1,
                digit,
                next_tight,
            )
            best = max(best, score)

        return float(best)

    def log_probability(self, rank):
        require(
            0 <= int(rank) < self.total,
            "Traženi indeks je van raspodele.",
        )

        digits = rank_digits(
            rank,
            base=self.base,
            width=self.width,
        )

        previous = self.base
        tight = True
        result = 0.0

        for stage, digit in enumerate(digits):
            digit = int(digit)
            result += float(self.conditional(stage, previous, tight)[digit])
            tight = tight and digit == int(self.upper[stage])
            previous = digit

        return result

    def maximum(self):
        total_mass = self.suffix_mass(0, self.base, True)

        require(
            np.isclose(total_mass, 1.0, atol=1e-10, rtol=0.0),
            "Raspodela celih kombinacija nije normalizovana.",
        )

        best_rank = None
        best_log_probability = -np.inf
        visited = 0

        def visit(stage, previous, tight, prefix, log_prefix):
            nonlocal best_rank, best_log_probability, visited

            visited += 1
            upper_bound = log_prefix + self.best_suffix(
                stage,
                previous,
                tight,
            )

            if upper_bound <= best_log_probability:
                return

            if stage == self.width:
                numbers = combination_from_rank(
                    prefix,
                    n=self.n,
                    k=self.k,
                )

                if longest_run(numbers) <= self.max_run:
                    best_rank = int(prefix)
                    best_log_probability = float(log_prefix)

                return

            children = []

            for digit, log_probability in enumerate(
                self.conditional(stage, previous, tight)
            ):
                if not np.isfinite(log_probability):
                    continue

                next_tight = tight and digit == int(self.upper[stage])
                next_log = log_prefix + float(log_probability)
                bound = next_log + self.best_suffix(
                    stage + 1,
                    digit,
                    next_tight,
                )

                children.append(
                    (bound, digit, next_tight, next_log)
                )

            children.sort(key=lambda item: (-item[0], item[1]))

            for bound, digit, next_tight, next_log in children:
                if bound <= best_log_probability:
                    break

                visit(
                    stage + 1,
                    digit,
                    next_tight,
                    prefix * self.base + digit,
                    next_log,
                )

        visit(0, self.base, True, 0, 0.0)

        require(
            best_rank is not None,
            "Raspodela nema dozvoljenu NEXT kombinaciju.",
        )

        numbers = combination_from_rank(
            best_rank,
            n=self.n,
            k=self.k,
        )

        require(
            combination_rank(numbers) == best_rank,
            "NEXT indeks i kombinacija se ne slažu.",
        )
        require(
            np.isclose(
                self.log_probability(best_rank),
                best_log_probability,
                atol=1e-10,
                rtol=0.0,
            ),
            "Masa izabranog maksimuma nije dosledna.",
        )

        return numbers, best_log_probability, visited


def internal_checks():
    """
    Provere bez slučajnih ulaza.
    Ne predstavljaju ranije izvršene testove.
    """
    # Bijekcija kombinacija i indeksa na potpuno pregledanom malom skupu.
    small_combinations = list(combinations(range(1, 9), 3))
    seen = set()

    for row in small_combinations:
        rank = combination_rank(row)
        reconstructed = combination_from_rank(rank, n=8, k=3)

        require(
            np.array_equal(reconstructed, row),
            "Kombinatorno indeksiranje nije bijektivno.",
        )
        seen.add(rank)

    require(
        seen == set(range(math.comb(8, 3))),
        "Kombinatorni indeksi imaju praznine.",
    )

    require(
        np.array_equal(
            combination_from_rank(0),
            np.arange(1, 8),
        ),
        "Donja granica indeksa nije ispravna.",
    )
    require(
        np.array_equal(
            combination_from_rank(MAX_RANK),
            np.arange(33, 40),
        ),
        "Gornja granica indeksa nije ispravna.",
    )

    # Direktan Qiskit izlaz naspram brzog trening računa.
    positions = np.arange(BASE, dtype=np.float64)
    state = (0.2 + positions / BASE) * np.exp(
        0.17j * positions ** 2
    )
    state /= np.linalg.norm(state)

    theta = 0.07 + 0.137 * np.arange(PARAMETERS)
    probability, jacobian = quantum_probability_and_jacobian(
        state,
        theta,
    )

    direct = Statevector(state).evolve(filter_circuit(theta))
    require(
        np.allclose(
            probability,
            np.abs(direct.data) ** 2,
            atol=1e-10,
        ),
        "Trening račun se razlikuje od direktnog Qiskit izlaza.",
    )

    # Nezavisna parameter-shift provera svih izvoda verovatnoća.
    for parameter in range(PARAMETERS):
        plus = theta.copy()
        minus = theta.copy()
        plus[parameter] += np.pi / 2.0
        minus[parameter] -= np.pi / 2.0

        plus_probability = np.abs(
            Statevector(state).evolve(filter_circuit(plus)).data
        ) ** 2
        minus_probability = np.abs(
            Statevector(state).evolve(filter_circuit(minus)).data
        ) ** 2

        reference = 0.5 * (plus_probability - minus_probability)

        require(
            np.allclose(jacobian[parameter], reference, atol=1e-9),
            "LMS gradijent se razlikuje od parameter-shift izvoda.",
        )

    conditional, conditional_jacobian = condition_probability(
        probability,
        jacobian,
        limit=14,
    )

    require(
        np.allclose(conditional_jacobian.sum(axis=1), 0.0, atol=1e-9),
        "Izvod normalizovane raspodele nema sumu nula.",
    )

    # Provera izvoda nakon uslovljavanja.
    epsilon = 1e-6
    parameter = 3
    plus = theta.copy()
    minus = theta.copy()
    plus[parameter] += epsilon
    minus[parameter] -= epsilon

    plus_p = np.abs(
        Statevector(state).evolve(filter_circuit(plus)).data
    ) ** 2
    minus_p = np.abs(
        Statevector(state).evolve(filter_circuit(minus)).data
    ) ** 2

    plus_p[15:] = 0.0
    minus_p[15:] = 0.0
    plus_p /= plus_p.sum()
    minus_p /= minus_p.sum()

    finite_difference = (plus_p - minus_p) / (2.0 * epsilon)

    require(
        np.allclose(
            conditional_jacobian[parameter],
            finite_difference,
            atol=1e-6,
        ),
        "Izvod kvantnog uslovljavanja nije ispravan.",
    )

    # Hronologija istorijskog kodiranja.
    test_ranks = np.array([0, 1, 35, 712, 1040, 9000], dtype=np.int64)
    test_digits = np.vstack([rank_digits(rank) for rank in test_ranks])

    all_states = history_states(test_ranks, test_digits)
    prefix_states = history_states(test_ranks[:4], test_digits[:4])

    require(
        np.allclose(all_states[:4], prefix_states, atol=1e-12),
        "Buduća kola menjaju ranije istorijske ulaze.",
    )

    # Nezavisna potpuna provera malog dekodera.
    small_base = 4
    small_width = 3
    table = np.empty(
        (small_width, small_base + 1, small_base),
        dtype=np.float64,
    )

    for stage in range(small_width):
        for previous in range(small_base + 1):
            values = np.array(
                [
                    1.0 + (stage + 1) * (previous + 2) + (digit + 1) ** 2
                    for digit in range(small_base)
                ]
            )
            table[stage, previous] = values / values.sum()

    distribution = RankDistribution(table, n=8, k=3, max_run=2)

    probabilities = []
    allowed_log_probabilities = []

    for rank in range(math.comb(8, 3)):
        log_probability = distribution.log_probability(rank)
        probabilities.append(math.exp(log_probability))

        row = combination_from_rank(rank, n=8, k=3)
        if longest_run(row) <= 2:
            allowed_log_probabilities.append(log_probability)

    require(
        np.isclose(math.fsum(probabilities), 1.0, atol=1e-12),
        "Potpuno pregledana mala raspodela nije normalizovana.",
    )

    _, selected_log_probability, _ = distribution.maximum()

    require(
        np.isclose(
            selected_log_probability,
            max(allowed_log_probabilities),
            atol=1e-12,
        ),
        "Pretraga sa granicama nije izabrala globalni dozvoljeni maksimum.",
    )


def run_file(path):
    draws = read_draws(path)
    ranks, digits = encode_draws(draws)
    states = history_states(ranks, digits)

    transition_count = len(draws) - 1
    train_end = int(TRAIN_FRACTION * transition_count)
    valid_end = int(VALID_END_FRACTION * transition_count)

    require(
        0 < train_end < valid_end < transition_count,
        "Neispravna hronološka podela.",
    )

    print()
    print(path.name)

    best_key = None
    best_rate = None
    best_validation = None

    for learning_rate in LEARNING_RATES:
        model = QuantumLMS(learning_rate).fit(
            states,
            digits,
            train_end,
        )

        validation = evaluate(
            model,
            states[train_end:valid_end],
            digits[train_end + 1:valid_end + 1],
        )

        key = (validation.brier, validation.nll)

        if (
            np.isfinite(validation.brier)
            and np.isfinite(validation.nll)
            and (best_key is None or key < best_key)
        ):
            best_key = key
            best_rate = float(learning_rate)
            best_validation = validation

    require(
        best_validation is not None,
        "Nije pronađen validan LMS korak.",
    )

    # Korak je sada zaključan. Test ga ne menja.
    test_model = QuantumLMS(best_rate).fit(
        states,
        digits,
        valid_end,
    )

    test_metrics = evaluate(
        test_model,
        states[valid_end:transition_count],
        digits[valid_end + 1:],
    )

    # Završno učenje obuhvata sve istorijske prelaze.
    final_model = QuantumLMS(best_rate).fit(
        states,
        digits,
        transition_count,
    )

    require(
        final_model.trained_transitions == len(draws) - 1,
        "Završno učenje nije obuhvatilo sve istorijske prelaze.",
    )

    table = final_model.probability_table(states[-1])
    distribution = RankDistribution(table)
    next_numbers, next_log_probability, visited = distribution.maximum()

    require(
        len(next_numbers) == PICK_COUNT
        and len(np.unique(next_numbers)) == PICK_COUNT
        and np.all((next_numbers >= 1) & (next_numbers <= NUMBER_COUNT)),
        "NEXT nije validna kombinacija 7/39.",
    )
    require(
        longest_run(next_numbers) <= MAX_CONSECUTIVE,
        "NEXT ima više od četiri uzastopna broja.",
    )

    print_metrics("Validacija", best_validation)
    print_metrics("Test", test_metrics)
    print(
        "NEXT:",
        " ".join(f"{int(value):02d}" for value in next_numbers),
    )

    if DETAILS:
        print(
            f"Kola: {len(draws)}"
            f" | Završnih prelaza: {transition_count}"
        )
        print(
            f"Trening: {train_end}"
            f" | Validacija: {valid_end - train_end}"
            f" | Test: {transition_count - valid_end}"
        )
        print(f"LMS korak: {best_rate:g}")
        print(f"Posećenih čvorova pri NEXT pretrazi: {visited}")
        print(
            f"Masa NEXT unutar modela: "
            f"{math.exp(next_log_probability):.12g}"
        )

    return {
        "file": path.name,
        "next": tuple(int(value) for value in next_numbers),
        "history_hash": hashlib.sha256(draws.tobytes()).hexdigest(),
        "table": table,
    }


def check_cross_file_results(results):
    groups = {}

    for result in results:
        groups.setdefault(result["next"], []).append(result)

    for group in groups.values():
        if len(group) < 2:
            continue

        print()
        print(
            "Provera istog NEXT:",
            " | ".join(item["file"] for item in group),
        )

        if len({item["history_hash"] for item in group}) == 1:
            print("Učitane istorije su identične.")
        else:
            print("Istorije se razlikuju; modeli su učeni zasebno.")

        reference = group[0]["table"]
        same_tables = all(
            np.allclose(
                reference,
                item["table"],
                atol=1e-12,
                rtol=0.0,
            )
            for item in group[1:]
        )

        if same_tables:
            print(
                "Završne kvantne tabele su jednake;"
                " potreban je detaljniji pregled."
            )
        else:
            print(
                "Završne kvantne tabele se razlikuju;"
                " isti maksimum ostaje nepromenjen."
            )


def main():
    print("Quantum LMS V1")
    print("Adaptivni amplitudni filter | kvadratna greška | 5 kubita")
    print("Brier uslovnih raspodela i NLL cele kombinacije: niže je bolje.")

    internal_checks()

    if DETAILS:
        print("Ugrađene kvantne i matematičke provere: prošle.")

    results = []
    failures = []

    for path in FILES:
        try:
            results.append(run_file(path))
        except Exception as error:
            failures.append(path.name)
            print()
            print(f"GREŠKA — {path.name}")
            print(f"{type(error).__name__}: {error}")

    check_cross_file_results(results)

    if failures:
        print()
        print("Nisu završeni svi CSV fajlovi.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()



"""
Quantum LMS V1
Adaptivni amplitudni filter | kvadratna greška | 5 kubita
Brier uslovnih raspodela i NLL cele kombinacije: niže je bolje.

loto7_4736_k99.csv
Validacija: Brier 0.966667 | NLL 16.9592 | kola 710
Test: Brier 0.967847 | NLL 17.0028 | kola 711
NEXT: 05 09 26 32 35 36 37

loto7_4736_k99_loto_2990.csv
Validacija: Brier 0.966869 | NLL 16.9782 | kola 448
Test: Brier 0.967177 | NLL 16.9928 | kola 449
NEXT: 07 12 13 20 30 32 37

loto7_4736_k99_loto_plus_1746.csv
Validacija: Brier 0.968404 | NLL 17.1321 | kola 262
Test: Brier 0.966851 | NLL 16.9952 | kola 262
NEXT: 02 06 15 21 28 37 39
"""



"""
LMS princip: model predvidi raspodelu, zatim koriguje parametre prema kvadratnoj grešci i osetljivosti izlaza na istorijski ulaz.

Koristim adaptivni kvantni filter na pet kubita. 
Njegove amplitude određuju raspodelu cele kombinacije kroz njen numerički indeks. 


V1 je nelinearna, normalizovana LMS adaptacija kvantnog filtera. 
Qiskit amplitude određuju raspodelu; greška te raspodele koriguje parametre kola. 
Završno učenje prolazi kroz sve istorijske prelaze.

Model koristi do 31 prethodnog kola po ulazu. 
Raspodelu cele kombinacije predstavlja kroz pet cifara njenog indeksa u osnovi 32. 
To je ograničenje izabrane konstrukcije, ne projekcija u 7 x 39.

Ugrađene provere obuhvataju Qiskit izlaz, gradijente, normalizaciju, hronologiju i maksimum dekodera.


LMS: prilagođavanje prediktora posle svake poznate greške.

LMS radi sledeće:
1. Iz prethodnih uzoraka predvidi sledeći.
2. Sačeka stvarni rezultat.
3. Izračuna grešku.
4. Promeni koeficijente prema grešci i ulazu.

Princip hronološkog prilagođavanja. 
Svako kolo prvo mora biti predviđeno, pa tek onda upotrebljeno za korekciju. 
Tako budući rezultat ne ulazi u sopstvenu predikciju.

Standardni LMS daje linearnu procenu vrednosti. 

Kvantna adaptacija prilagođava parametre kola čije amplitude određuju prediktivnu raspodelu. 
"""
