"""Tabuleiros de exemplo 9×9 (81 caracteres, '0' = vazio)."""


def _from_clues(clues):
    g = [0] * 81
    for r, c, k in clues:
        g[r * 9 + c] = k
    return "".join(map(str, g))


EXAMPLES = {
    # Exemplo clássico de 30 pistas, solução única.
    "classico": "530070000600195000098000060800060003400803001700020006060000280000419005000080079",
    # Solução completa do exemplo clássico (tabuleiro sem células vazias).
    "classico_solucao": "534678912672195348198342567859761423426853791713924856961537284287419635345286179",
    # Dois '5' na primeira linha: pistas inconsistentes (conflito direto).
    "conflito_linha": "550070000600195000098000060800060003400803001700020006060000280000419005000080079",
    # Sem pistas repetidas na mesma unidade, mas inconsistente: a célula (0,0) fica sem
    # candidato (1–4 na linha, 5–8 na coluna e 9 no bloco).
    "conflito_sutil": _from_clues([(0, 3, 1), (0, 4, 2), (0, 5, 3), (0, 6, 4),
                                   (3, 0, 5), (4, 0, 6), (5, 0, 7), (6, 0, 8), (1, 1, 9)]),
}
