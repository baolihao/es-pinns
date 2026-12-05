import numpy as np

from es_pinns.data.dae import _classify_admittance_islands


def test_passive_component_is_classified_as_deenergized():
    y_adm = np.array([
        [1.0, -1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [0.0, 0.0, 2.0],
    ], dtype=np.complex128)

    passive, generator_components = _classify_admittance_islands(
        y_adm, gen_indices=[0])

    assert passive == [2]
    assert generator_components == [[0, 1]]


def test_multiple_generator_islands_are_visible_to_caller():
    y_adm = np.eye(2, dtype=np.complex128)

    passive, generator_components = _classify_admittance_islands(
        y_adm, gen_indices=[0, 1])

    assert passive == []
    assert generator_components == [[0], [1]]
