import os
from pyexpat import model

import numpy as np
import math
import crcmod
import binascii
import numpy as np
import galois

class nr_phy:
    def __init__(self, mcs_table_num, mcs_index, n_prb, n_sym, n_layers, n_tx_antennas, pmi, number_of_dmrs_symbols, other_overhead, crc_length):
        
        MCS_TABLE = {}

        MCS_TABLE[1] = {
            0: (2,  120),
            1: (2,  157),
            2: (2,  193),
            3: (2,  251),
            4: (2,  308),
            5: (2,  379),
            6: (2,  449),
            7: (2,  526),
            8: (2,  602),
            9: (2,  679),
            10: (4,  340),
            11: (4,  378),
            12: (4,  434),
            13: (4,  490),
            14: (4,  553),
            15: (4,  616),
            16: (4,  658),
            17: (6,  438),
            18: (6,  466),
            19: (6,  517),
            20: (6,  567),
            21: (6,  616),
            22: (6,  666),
            23: (6,  719),
            24: (6,  772),
            25: (6,  822),
            26: (6,  873),
            27: (6,  910),
            28: (6,  948),
        }

        # TS 38.214 Table 5.1.3.1-2 (256QAM)
        MCS_TABLE[2] = {
            0: (2,  120),
            1: (2,  193),
            2: (2,  308),
            3: (2,  449),
            4: (2,  602),
            5: (4,  378),
            6: (4,  434),
            7: (4,  490),
            8: (4,  553),
            9: (4,  616),
            10: (4,  658),
            11: (6,  466),
            12: (6,  517),
            13: (6,  567),
            14: (6,  616),
            15: (6,  666),
            16: (6,  719),
            17: (6,  772),
            18: (6,  822),
            19: (6,  873),
            20: (8,  682),
            21: (8,  711),
            22: (8,  754),
            23: (8,  797),
            24: (8,  841),
            25: (8,  885),
            26: (8,  916),
            27: (8,  948),
        }

        # TS 38.214 Table 5.1.3.1-3 (Low SE, transform precoding)
        MCS_TABLE[3] = {
            0: (2,   30),
            1: (2,   40),
            2: (2,   50),
            3: (2,   64),
            4: (2,   78),
            5: (2,   99),
            6: (2,  120),
            7: (2,  157),
            8: (2,  193),
            9: (2,  251),
            10: (4,  308),
            11: (4,  379),
            12: (4,  449),
            13: (4,  526),
            14: (4,  602),
            15: (4,  679),
            16: (4,  340),
            17: (6,  378),
            18: (6,  434),
            19: (6,  490),
            20: (6,  553),
            21: (6,  616),
            22: (6,  658),
            23: (6,  699),
            24: (6,  772),
            25: (6,  567),
            26: (6,  616),
            27: (6,  666),
            28: (6,  772),
        }

        self.TBS_TABLE = [
            24,   32,   40,   48,   56,   64,   72,   80,   88,   96,
            104,  112,  120,  128,  136,  144,  152,  160,  168,  176,
            184,  192,  208,  224,  240,  256,  272,  288,  304,  320,
            336,  352,  368,  384,  408,  432,  456,  480,  504,  528,
            552,  576,  608,  640,  672,  704,  736,  768,  808,  848,
            888,  928,  984, 1032, 1064, 1128, 1160, 1192, 1224, 1256,
            1288, 1320, 1352, 1416, 1480, 1544, 1608, 1672, 1736, 1800,
            1864, 1928, 2024, 2088, 2152, 2216, 2280, 2344, 2408, 2472,
            2536, 2600, 2664, 2728, 2792, 2856, 2976, 3104, 3240, 3368,
            3496, 3624, 3752, 3824,
        ]
        
        
        self.mcs_table_num = mcs_table_num
        self.mcs_index = mcs_index
        self.n_prb = n_prb # min 1, max 275
        self.n_sym = n_sym
        self.n_layers = n_layers
        self.number_of_dmrs_symbols = number_of_dmrs_symbols
        self.other_overhead = other_overhead
        self.crc_length = crc_length
        
        self.Qm = MCS_TABLE[self.mcs_table_num][self.mcs_index][0]
        self.R = MCS_TABLE[self.mcs_table_num][self.mcs_index][1] / 1024
        
        self.n_RNTI = 12345  # or any value 0–65535
        self.n_ID = 678   # cell ID, 0–1007 - PCI
        
        self.n_tx_antennas = n_tx_antennas
        self.pmi = pmi
                
    def compute_tb(self):
        """
        DMRS (Demodulation Reference Signal) are pilot tones the receiver uses to estimate the channel.
        Number of CDM groups — CDM = Code Division Multiplexing. DMRS ports are grouped into CDM groups. Each CDM group occupies 6 subcarriers per RB.
        1 CDM group = 6 REs per RB per DMRS symbol
        2 CDM groups = 12 REs per RB per DMRS symbol

        In practice 2 CDM groups (12 REs) is the most common

        the network can configure either 1 or 2 DMRS symbols in the slot
        default is dmrs_overhead = 12 * number_of_dmrs_symbols

        n_prb: number of PRBs allocated to the user
        n_sym: number of OFDM symbols in the slot (14 for normal CP)
        number_of_dmrs_symbols: 1 or 2
        other_overhead: any additional overhead (e.g., PDCCH, SSB, etc.)
        
        DMRS: 1 CDM group (6 REs) or 2 CDM groups (12 REs) per PRB per DMRS symbol
        """
        dmrs_overhead = self.number_of_dmrs_symbols
        total_overhead = dmrs_overhead + self.other_overhead
        
        #total slots in one PRB
        n_re_per_prb = 12 * self.n_sym - total_overhead
        
        n_re_per_prb = min(n_re_per_prb, 156) # max number of REs per PRB is 156 (12 subcarriers * 14 symbols - 12 DMRS REs) - spec cap
        
        #total slots in all PRBs
        self.N_RE = self.n_prb * n_re_per_prb
        
        
        """
        N_Info: number of information bits that can be transmitted in the slot
        N_RE: number of resource elements available for data transmission
        Qm: modulation order (bits/symbol)
        R: code rate (0 < R <= 1)
        n_layers: number of MIMO layers (default 1 for SISO)
        """
        # Calculate the number of information bits
        N_info = self.N_RE * self.Qm * self.R * self.n_layers
        
        #https://www.sharetechnote.com/html/5G/5G_MCS_TBS_CodeRate.html#:~:text=This%20is%20an%20illustration%20based%20on%2038.214%20%2D%205.1.3.2%20Transport%20block%20size%20determination.
        
        #38.214 - 5.1.3.2
        if N_info <= 3824:
            N_info_p = max(N_info, 24) # minimum TBS is 24 bits
            N_info_p = min(N_info_p, 3824) # maximum TBS for small packets
            
            n = max(3, math.floor(math.log2(N_info_p)) - 6)
            N_info_p = max(24, 2**n * math.floor(N_info_p / 2**n))
            
            for tbs in self.TBS_TABLE:
                if tbs >= N_info_p:
                    TBS = tbs
                    break
        
        else:
            n = math.floor(math.log2(N_info - 24)) - 5
            N_info_p = 2**n * round((N_info - 24) / 2**n)
            
            if self.R <= 0.25:
                C = math.ceil((N_info_p + 24) / 3816)
                TBS = 8 * C * math.ceil((N_info_p + 24) / (8*C)) - 24
                
            elif N_info_p >= 8424:
                C = math.ceil((N_info_p + 24) / 8424)
                TBS = 8 * C * math.ceil((N_info_p + 24) / (8*C)) - 24
                
            else:
                TBS = 8 * math.ceil((N_info_p + 24) / 8) - 24
                
        t_bits = np.random.randint(0, 2, size=TBS)
        
        print(f"Length of transport block (TBS): {TBS} bits")
        
        return t_bits
    
    
    def compute_crc(self, input, crc_poly):
        """
        Parameters are based on 3GPP TS 38.212 Section 5.1.1.
        crc_poly:
        CRC24A: 0x1864cfb (D^24 + D^23 + D^18 + D^17 + D^14 + D^11 + D^10 + D^7 + D^6 + D^5 + D^4 + D^3 + D + 1)
        CRC24B: 0x1800063 (D^24 + D^23 + D^6 + D^5 + D + 1)
        
        Parameters are based on 3GPP TS 38.212 Section 5.1.1.
        width: 24
        poly: 0x1864cfb (D^24 + D^23 + D^18 + D^17 + D^14 + D^11 + D^10 + D^7 + D^6 + D^5 + D^4 + D^3 + D + 1)
        init_value: 0xffffff
        refin: True
        refout: True
        xorout: 0x000000
        """
        
        # Define the CRC function with specific parameters
        crc24a_fun = crcmod.mkCrcFun(crc_poly, initCrc=0xffffff, rev=True, xorOut=0x000000)
        
        # Calculate the CRC checksum
        checksum = crc24a_fun(input)
                
        # Ensure the result is a 24-bit integer
        checksum &= 0xFFFFFF 
                
        crc_binary = np.array(list(bin(checksum)[2:]), dtype=int)
                
        # Pad the binary representation to ensure it is 24 bits long
        crc_binary = np.pad(crc_binary, (24 - len(crc_binary), 0), 'constant', constant_values=0)
        
        return crc_binary
    
    
    def calculate_tb_plus_crc(self, t_bits):
        
        crc_poly = 0x1864cfb # CRC24A polynomial
        crc_binary = self.compute_crc(t_bits, crc_poly)
        
        print(f"Length of CRC: {len(crc_binary)} bits")
        
        tb_plus_crc = np.concatenate((t_bits, crc_binary))
        
        print(f"Length of transport block + CRC: {len(tb_plus_crc)} bits")
        
        return tb_plus_crc
    
    def calculate_code_blocks(self, tb_plus_tb_crc_bits):
        """
        B = TB + CRC
        Kcb = max code block size (3840 for base graph 2, 8448 for base graph 1)
        L = code block CRC
        C = number of code blocks = ceil(B / (Kcb - L)))
        B' = effective payload = B + C * L (bits after adding code block CRCs)
        """
        
        B = len(tb_plus_tb_crc_bits)
        
        #https://www.sharetechnote.com/html/5G/image/5G_LDPC_HighLevelProcedure_01.png

        base_graph = 2
        Kcb = 3840

        if ((B > 3824) and (self.R > 0.25)) or ((B > 292) and (self.R > 0.67)):
            base_graph = 1
            Kcb = 8448
            
        if B <= Kcb:
            C = 1
            L = 0
            B_prime = B
        else:
            L = 24
            C = math.ceil(B / (Kcb - L))
            B_prime = B + C * L
            
        code_block_before_code_block_crc_and_filler = tb_plus_tb_crc_bits.reshape(C, -1)
        
        #K' = each code block size = ceil(B' / C) - this is the number of information bits per code block before adding code block CRC, before filler bits
        K_prime = math.ceil(B_prime / C)
        
        #https://www.sharetechnote.com/html/5G/image/38_212_Table_Table%205.3.2_1.png

        #Zc = Lifting size

        Zc_dict = {}

        Zc_dict[0] = [2, 4, 8, 16, 32, 64, 128, 256]
        Zc_dict[1] = [3, 6, 12, 24, 48, 96, 192, 384]
        Zc_dict[2] = [5, 10, 20, 40, 80, 160, 320]
        Zc_dict[3] = [7, 14, 28, 56, 112, 224]
        Zc_dict[4] = [9, 18, 36, 72, 144, 288]
        Zc_dict[5] = [11, 22, 44, 88, 176, 352]
        Zc_dict[6] = [13, 26, 52, 104, 208]
        Zc_dict[7] = [15, 30, 60, 120, 240]
        
        #Kb = number of information columns in the base graph
        if base_graph == 1:
            Kb = 22
        else:
            if B > 640:
                Kb = 10
            elif B > 560:
                Kb = 9
            elif B > 192:
                Kb = 8
            else:
                Kb = 6
                
        #K' = minimum value of Zc, such that Kb x Zc = K >= K'
        all_possible_K = sorted([[z, Kb * z, iLS] for iLS in Zc_dict for z in Zc_dict[iLS]])
        
        for k in all_possible_K:
            if k[1] >= K_prime:
                Zc = k[0]
                K = k[1]
                iLS = k[2]
                break
            
        #Filler bits, F = K- K'
        F = K - K_prime
        
        #CRC Matrix - each code block gets its own CRC, so C rows and 24 columns (for CRC24A)
        if L != 0:
            crc_matrix = np.zeros((C, 24), dtype=int)
        
            for code_block in range(C):
                crc_matrix[code_block] = self.compute_crc(code_block_before_code_block_crc_and_filler[code_block, :], 0x1800063)
                
            code_blocks_after_crc = np.concatenate((code_block_before_code_block_crc_and_filler, crc_matrix), axis=1)
            
        else:
            code_blocks_after_crc = code_block_before_code_block_crc_and_filler
        
        
        #Filler bits are -1, but replaced with 0 when encoding
        if F > 0:
            filler_matrix = np.zeros((C, F), dtype=int)
        
            code_blocks_after_segmentation = np.concatenate((code_blocks_after_crc, filler_matrix), axis=1)
            
        else:
            code_blocks_after_segmentation = code_blocks_after_crc
        
        print(f"Number of code blocks (C): {C}")
        print(f"Number of information bits (data bits + code block CRC) per code block (K'): {K_prime} bits")
        print(f"Number of CRC bits per code block (L): {L} bits")
        print(f"Number of filler bits (F): {F} bits")
        print(f"Total bits per code block after adding CRC and filler: {K} bits")
        print(f"Shape of code blocks after segmentation: {code_blocks_after_segmentation.shape} (C rows, K columns)")
        
        return C, K_prime, L, F, K, base_graph, Zc, iLS, Kb, code_blocks_after_segmentation
        
    def construct_parity_check_matrix(self, base_graph, Zc, iLS):
        """
        Take basegraph for the given parameters (base_graph (1 or 2), Zc, iLS)
        Zc = lifting size
        For each non-negative entry in the base graph, replace with a Zc x Zc cyclic shift of the identity matrix of size Zc.
        For each entry with value -1, replace with a Zc x Zc all-zero matrix.
        base graph 1 = 46 rows by 68 columns, base graph 2 = 42 rows by 52 columns
        H = (46 x Zc) by (68 x Zc) for base graph 1, (42 x Zc) by (52 x Zc) for base graph 2
        The first 2*Zc bits are punctured
        """
        
        filename = f"NR_{int(base_graph)}_{int(iLS)}_{int(Zc)}.txt"
        filename = os.path.join("base_graphs", filename)
        
        base_graph = np.loadtxt(filename, dtype=int)

        bg_rows, bg_cols = base_graph.shape

        H = np.zeros((bg_rows * Zc, bg_cols * Zc), dtype=np.uint8)

        for i in range(bg_rows):
            for j in range(bg_cols):
                v = base_graph[i, j]
                if v == -1:
                    continue  # leave as zeros
                # circulant shift: roll identity by v
                cpm = np.roll(np.eye(Zc, dtype=np.uint8), v, axis=1)
                
                H[i*Zc:(i+1)*Zc, j*Zc:(j+1)*Zc] = cpm
                
        return H
    
    def calculate_code_blocks_after_encoding(self, base_graph, Kb, Zc, iLS, code_blocks_after_segmentation):
        """
        Calculate the code blocks after encoding using the parity check matrix.
        
        **The encoding condition is:**
        ```
        Hs × s + Hp × p = 0  (mod 2)
        ```

        Where `s` is your systematic bits (your code block) and `p` is the parity bits you need to find.

        Rearranging:
        ```
        Hp × p = Hs × s  (mod 2)
        
        i.e., p = Hp^-1 x (Hs x s)
        
        Ultimately, Hv = 0
        H = parity check matrix
        v = code block with parity
        """
        
        C = len(code_blocks_after_segmentation) #number of code blocks
        
        H = self.construct_parity_check_matrix(base_graph, Zc, iLS)
            
        #Systematic columns = data columns = Kb * Zc = K = len of each code_blocks_after_segmentation
        k_cols = Kb * Zc
        
        #Kb = 22 (BG1, and Kb = 10 (BG2) ensure that Hp is always square, so we can solve for p using linear algebra
        #if Kb < 10 (BG2), we will add 0s to the Hp part
        
        additional_cols = 0
        
        if Kb < 10:
            additional_cols = 10 - Kb
            
            filler_cols = (10 - Kb) * Zc
            
            #padding the codewords with zeros to match the number of columns in H
            code_blocks_after_segmentation = np.hstack([np.zeros((C, filler_cols), dtype=np.uint8), code_blocks_after_segmentation])
            
        k_cols = (Kb + additional_cols) * Zc
        
        
        Hs = H[:, :k_cols] #systematic part
        Hp = H[:, k_cols:] #parity part
        
        GF = galois.GF(2)
        
        #Hp
        A = GF(Hp)
        
        #Hs × s  (mod 2)
        B = GF(np.column_stack([Hs.dot(code_blocks_after_segmentation[i, :]) % 2 for i in range(C)]))
        
        #P shape: (46*Zc, C) — need to transpose to (C, 46*Zc)
        P = np.linalg.solve(A, B)
        
        #C, 46*Zc
        P = np.array(P).T
        
        #check random codeword (Hv = 0)
        random_codeword_index = np.random.randint(C)
        #result = H.dot(codewords[random_codeword_index, :]) % 2
        result = (Hs.dot(code_blocks_after_segmentation[random_codeword_index, :]) + Hp.dot(P[random_codeword_index, :])) % 2
        
        """
        Puncturing: the first 2*Zc bits of the parity are punctured (not transmitted)
        Codeword Length, N = 68*Zc (base graph 1) or 52*Zc (base graph 2)
        Systematic bits = Kb * Zc
        2*Zc parity bits are punctured
        i.e., Mother Coee Rate = Systematic bits / (Systematic bits + Parity bits) = (Kb * Zc) / (66*Zc) = 22/66 = 1/3 for base graph 1, (Kb * Zc) / (50*Zc) = 10/50 = 1/5 for base graph 2
        """
        P = P[:, 2*Zc:] #puncture the first 2*Zc parity bits
        
        codewords = np.hstack([code_blocks_after_segmentation, P])  # shape (C, 68*Zc)
        
        print(f"Number of code blocks (C): {C}")
        print(f"Number of systematic bits per code block (Kb * Zc): {k_cols} bits")
        print(f"Number of parity bits per code block: {codewords.shape[1] - k_cols} bits")
        print(f"Number of bits in each codeword with parity: {codewords.shape[1]} bits")
        print(f"H.v for random codeword {random_codeword_index}: {np.sum(result != 0)} (should be 0)")
        print(f"Code Rate: {k_cols / codewords.shape[1]:.4f}")
        
        return codewords
    
    def calculate_code_blocks_after_rate_matching(self, K, L, F, code_blocks_after_encoding):
        """
        Rate matching: if the number of bits after encoding is greater than the number of bits that can be transmitted (E = G/C), we need to select which bits to transmit.
        The standard defines a specific interleaving pattern for selecting bits to transmit.
        If the number of bits after encoding is less than the number of bits that can be transmitted, we need to repeat some bits.
        The standard defines a specific interleaving pattern for repeating bits.
        """
        
        """
        K - number of bits in each code block that was fed into the encoder (including CRC and filler bits)
        L - number of CRC bits added to each code block (0 if only one code block)
        F - number of filler bits added to each code block (0 if no filler bits needed)
        """
        
        #Number of resource elemenets available for transmission = self.N_RE
        
        #Total bits available for data in NRE resource elements = G = N_RE * Qm * n_layers
        G = self.N_RE * self.Qm * self.n_layers
        
        #Number of code blocks after encoding = C = len(code_blocks_after_encoding)
        C = len(code_blocks_after_encoding)
        
        #E = Number of bits allowed to be sent for each code block, E = G/C
        #C blocks may not divide evenly, so the spec splits them into two groups (if they did E = G / C, then all blocks would have E bits)
        E_plus  = self.Qm * self.n_layers * math.ceil(G / (self.n_layers * self.Qm * C))
        E_minus = self.Qm * self.n_layers * math.floor(G / (self.n_layers * self.Qm * C))
        
        #C_plus codewords will have E_plus bits, and C_minus codewords will have E_minus bits, where C_plus + C_minus = C and C_plus * E_plus + C_minus * E_minus = G
        C_plus = G // self.n_layers // self.Qm - math.floor(G / (self.n_layers * self.Qm * C)) * C
        
        #Number of bits in each codeword (some codewords may have E_plus bits, and some may have E_minus bits, depending on how G divides into C blocks)
        E_r = [E_plus if r < C_plus else E_minus for r in range(C)]
        
        #4 starting indices for circular buffer for each rv (redundancy version) - 4 each for bg1 and bg2, but we will only use the first one (rv0) for now
        #Table 5.4.2.1-2: Starting position of different redundancy versions, k = 0, 1, 2, 3 for rv0, rv1, rv2, rv3
        rv_startindex = {0:0}
        rv_index = 0

        rate_matched_codewords_dict = {}

        #Select bits
        for r in range(C):
            circular_buffer = code_blocks_after_encoding[r, :]
            
            N = len(circular_buffer)
            
            indices = [(rv_startindex[rv_index] + i) % N for i in range(E_r[r])]
            
            rate_matched_codewords_dict[r] = circular_buffer[indices]
            
        print(f"Coding rate based on mcs_index and mcs_table_num: {self.R:.2f}")
        print(f"Effective coding rate after rate matching ((K - L - F)/(Length of rate-matched codeword)): {(K - L - F) / E_plus:.2f} (lower bound), {(K - L - F) / E_minus:.2f} (upper bound)")
        
        return G, rate_matched_codewords_dict
    
    def compute_interleaved_codewords(self, rate_matched_codewords_dict):
        """
        5.4.2.2 Bit interleaving for PDSCH
        Qm = modulation order (bits/symbol)
        Create Qm rows for each code word, and read bits column-wise to create interleaved codewords.
        """
        
        interleaved_codewords_dict = {}

        for r, codeword in rate_matched_codewords_dict.items():
            #reshape the codeword into Qm rows
            
            E = len(codeword)
            
            # write row by row
            codeword_matrix = codeword.reshape(self.Qm, E // self.Qm)
            
            # read column by column
            interleaved_codewords_dict[r] = codeword_matrix.T.flatten()
            
        return interleaved_codewords_dict
    
    def compute_concatenated_bit_stream(self, interleaved_codewords_dict):
        """
        Concatenate the interleaved codewords to create the final bit stream to be transmitted.
        """
        
        concatenated_bit_stream = np.concatenate(list(interleaved_codewords_dict.values()))
        
        print(f"Length of concatenated bit stream to be transmitted (G): {len(concatenated_bit_stream)} bits")
        
        return concatenated_bit_stream
    
    def gold_sequence_generator(self, c_init, length):
        """
        Used to generate the scrambling sequence for the PDSCH.
        Used to create DMRS sequences.
        
        Gold sequence generator uses two length-31 shift registers
        x1 always starts the same way
        x1[0] = 1, and the rest are 0s

        x2 initialized from c_init
        x2[i] = (c_init >> i) & 1 for i in range(31)
        
        Advance both registers 1600 times (spec requirement)

        The recurrence relations are:
        x1(n+31) = (x1(n+3) + x1(n)) % 2
        x2(n+31) = (x2(n+3) + x2(n+2) + x2(n+1) + x2(n)) % 2

        At each iteration:
        Output a bit — XOR the current front of x1 and x2 together (x1[0] + x2[0]) % 2. That's your scrambling bit c(n).
        Advance x1 — compute the next bit using the recurrence (x1[3] + x1[0]) % 2, shift the register left by 1, and push the new bit in at the back.
        Advance x2 — same idea but with four terms (x2[3] + x2[2] + x2[1] + x2[0]) % 2, shift left, push new bit in at the back.
        Repeat for length iterations until you have enough scrambling bits.
        """
        
        #Gold sequence generator uses two length-31 shift registers
        # x1 always starts the same way
        x1 = np.zeros(31, dtype=np.uint8)
        x1[0] = 1

        # x2 initialized from c_init
        x2 = np.zeros(31, dtype=np.uint8)
        for i in range(31):
            #shift c_init right by i bits, and take the least significant bit
            x2[i] = (c_init >> i) & 1
            
        """
        Advance both registers 1600 times (spec requirement)

        The recurrence relations are:
        x1(n+31) = (x1(n+3) + x1(n)) % 2
        x2(n+31) = (x2(n+3) + x2(n+2) + x2(n+1) + x2(n)) % 2
        """

        for _ in range(1600):
            new_x1 = (x1[3] + x1[0]) % 2
            new_x2 = (x2[3] + x2[2] + x2[1] + x2[0]) % 2
            x1 = np.roll(x1, -1)
            x1[-1] = new_x1
            x2 = np.roll(x2, -1)
            x2[-1] = new_x2
            
        
        seq = np.zeros(length, dtype=np.uint8)

        """
        At each iteration:
        Output a bit — XOR the current front of x1 and x2 together (x1[0] + x2[0]) % 2. That's your scrambling bit c(n).
        Advance x1 — compute the next bit using the recurrence (x1[3] + x1[0]) % 2, shift the register left by 1, and push the new bit in at the back.
        Advance x2 — same idea but with four terms (x2[3] + x2[2] + x2[1] + x2[0]) % 2, shift left, push new bit in at the back.
        Repeat for length iterations until you have enough scrambling bits.
        """

        for n in range(length):
            seq[n] = (x1[0] + x2[0]) % 2
            new_x1 = (x1[3] + x1[0]) % 2
            new_x2 = (x2[3] + x2[2] + x2[1] + x2[0]) % 2
            x1 = np.roll(x1, -1)
            x1[-1] = new_x1
            x2 = np.roll(x2, -1)
            x2[-1] = new_x2
            
        return seq
        
        
    
    def compute_scrambled_bit_stream(self, concatenated_bit_stream):
        """
        https://www.sharetechnote.com/html/5G/5G_PDSCH.html#Scrambling:~:text=original%20transport%20block.-,(7)%20Scrambling,-Scrambling%20process%20is
        Scrambling process is the step that introduces randomness to the transmitted data, ensuring uniform power distribution, interference management, data privacy, and accurate channel estimation.
        
        """
        
        #n_RNTI — the UE's radio network temporary identifier (16 bit value, unique per UE)
        #n_ID — the cell ID (0–1007) - PCI
        #q is the codeword index — it indicates which transport codeword is being scrambled. (0 for the first codeword, 1 for the second codeword if present)

        q = 0  # Assuming we are scrambling the first codeword

        c_init = (self.n_RNTI * 2**15) + (q * 2**14) + self.n_ID
        
        seq = self.gold_sequence_generator(c_init, len(concatenated_bit_stream))
            
        #XOR the scrambling sequence with the concatenated bit stream to get the scrambled bits
        scrambled_bits  = concatenated_bit_stream ^ seq
        
        return scrambled_bits
    
    def compute_modulated_symbols(self, bits):
        #https://www.etsi.org/deliver/etsi_ts/138200_138299/138211/15.03.00_60/ts_138211v150300p.pdf
        #Modulation mapper based on 3GPP TS 38.211 Section 5.1.3 Modulation mapper
        #Each symbol would be I + jQ, where I and Q are the in-phase and quadrature components, respectively. The constellation points are normalized to have unit average power.
        
        b = bits
        
        if self.Qm == 2:  # QPSK
            symbols = np.array([(1/np.sqrt(2)) * ((1 - 2*b[i]) + 1j*(1 - 2*b[i+1])) for i in range(0, len(b), 2)])

        elif self.Qm == 4:  # 16QAM
            symbols = np.array([
                (1/np.sqrt(10)) * ((1 - 2*b[i]) * (2 - (1 - 2*b[i+2])) + 1j*(1 - 2*b[i+1]) * (2 - (1 - 2*b[i+3]))) for i in range(0, len(b), 4)])

        elif self.Qm == 6:  # 64QAM
            symbols = np.array([(1/np.sqrt(42)) * ((1 - 2*b[i]) * (4 - (1 - 2*b[i+2]) * (2 - (1 - 2*b[i+4]))) + 1j*(1 - 2*b[i+1]) * (4 - (1 - 2*b[i+3]) * (2 - (1 - 2*b[i+5])))) for i in range(0, len(b), 6)])

        elif self.Qm == 8:  # 256QAM
            symbols = np.array([
                (1/np.sqrt(170)) * ((1 - 2*b[i]) * (8 - (1 - 2*b[i+2]) * (4 - (1 - 2*b[i+4]) * (2 - (1 - 2*b[i+6])))) + 1j*(1 - 2*b[i+1]) * (8 - (1 - 2*b[i+3]) * (4 - (1 - 2*b[i+5]) * (2 - (1 - 2*b[i+7]))))) for i in range(0, len(b), 8)])

        print(f"Modulated {len(bits)} bits into {len(symbols)} symbols using Qm={self.Qm} modulation.")
        print(f"Average power of symbols: {np.mean(np.abs(symbols)**2):.4f} (should be close to 1 due to normalization)")
        
        return symbols
    
    def compute_layer_mapped_symbols(self, symbols):
        """
        Layers are used in MIMO transmission to send multiple data streams simultaneously. Each layer corresponds to a different spatial stream, and the symbols are mapped to these layers based on the number of layers configured for the transmission.
        Layers are essentially parallel channels that can be used to increase data rates. The number of layers (n_layers) determines how many independent data streams can be transmitted simultaneously. The symbols are distributed across these layers according to the MIMO scheme being used (e.g., spatial multiplexing, transmit diversity, etc.).
        Layers are mathematical abstractions (not the same as physical antenna ports)
        
        
        For PDSCH (downlink) and PUSCH (uplink), the maximum number of layers depends on the number of antenna ports and the UE capability:
        
        PDSCH:

        Single codeword: 1 to 4 layers
        Two codewords: 5 to8 layers
        Maximum is 8 layers total

        PUSCH:

        Single codeword: 1 to4 layers
        Maximum is 4 layers (uplink doesn't support two codewords)
        """
        
        # total symbols must be divisible by n_layers
        n_sym_per_layer = len(symbols) // self.n_layers
        
        # reshape into (n_layers, n_sym_per_layer)
        layer_mapped_symbols = symbols.reshape(self.n_layers, n_sym_per_layer)
        
        print(f"Mapped {len(symbols)} symbols to {self.n_layers} layers with {n_sym_per_layer} symbols per layer.")
        
        return layer_mapped_symbols
    
    def compute_pre_coding_matrices(self, n_layers, n_tx_antennas, pmi):
        """
        The number of layers can never exceed the number of antenna ports.
        
        Precoding takes your layer-mapped symbols and multiplies them by a precoding matrix W to map them onto physical antenna ports. The goal is to steer the signal toward the UE and make the layers as separable as possible at the receiver.
        
        Two modes:
            Codebook-based — W is chosen from a predefined set of matrices defined in TS 38.214 Table 5.2.2.2.1-1 (for 2 antennas) and Table 5.2.2.2.1-2 (for 4 antennas). The UE measures the channel and feeds back a PMI (Precoding Matrix Indicator) telling the gNB which matrix to use.
            Non-codebook — W is computed directly from channel estimates. More flexible but more complex.
            
        Precoding matrix, W = (n_antennas, n_layers)
        
        For 1 layer, 2 antennas, W = W = np.array([[1], [1]]) / np.sqrt(2)  # same layer with equal power on both antennas
        For 2 layers, 2 antennas, (2, 0): np.array([[1,  0], [0,  1]]) / np.sqrt(2)  # layer 1 on antenna 1, layer 2 on antenna 2
        
        pmi # Precoding Matrix Indicator (PMI) - feedback from UE to gNB indicating which precoding matrix to use from the codebook
        2 antenna ports:
            1 layer: PMI 0 to 5 → 6 PMIs
            2 layers: PMI 0 to 2 → 3 PMIs

        4 antenna ports:
            1 layer: PMI 0 to 15 → 16 PMIs
            2 layers: PMI 0 to 7 → 8 PMIs
            3 layers: PMI 0 to 2 → 3 PMIs
            4 layers: PMI 0 to 1 → 1 PMI
            
            
        3 antenna ports simply isn't defined in the 5G NR codebook spec.
        The standard only defines codebooks for 1, 2, 4, 8, 12, 16, 24, and 32 antenna ports. These are all powers of 2 (plus some multiples) because:

        DFT-based steering vectors work cleanest with powers of 2
        Antenna arrays are physically arranged in rectangular grids — 2*1, 2*2, 4*2, 4*4 etc.
        Hardware implementations (beamforming chips, DACs) are designed around powers of 2
        """
        
        #CODEBOOK[n_tx_antennas][n_layers][pmi] = W
        
        #W = (n_tx_antennas, n_layers)
        
        if n_layers > n_tx_antennas:
            raise ValueError(f"n_layers ({n_layers}) cannot exceed n_tx_antennas ({n_tx_antennas})")
        
        s = 1 / np.sqrt(2)
        s2 = 1 / 2
        s3 = 1 / np.sqrt(3)
        s8 = 1 / np.sqrt(8)

        CODEBOOK = {

            1: {
                1: {
                    0: np.array([[1]], dtype=complex)
                }
            },

            2: {
                1: {
                    0: np.array([[1], [0]], dtype=complex),
                    1: np.array([[0], [1]], dtype=complex),
                    2: np.array([[1], [ 1]], dtype=complex) * s,
                    3: np.array([[1], [-1]], dtype=complex) * s,
                    4: np.array([[1], [ 1j]], dtype=complex) * s,
                    5: np.array([[1], [-1j]], dtype=complex) * s,
                },
                2: {
                    0: np.array([[1,  0], [0,  1]], dtype=complex) * s,
                    1: np.array([[1,  1], [1, -1]], dtype=complex) * s,
                    2: np.array([[1,  1], [1j,-1j]], dtype=complex) * s,
                }
            },

            4: {
                1: {
                    0:  np.array([[1], [ 1], [ 1], [ 1]], dtype=complex) * s2,
                    1:  np.array([[1], [ 1j],[-1], [-1j]], dtype=complex) * s2,
                    2:  np.array([[1], [-1], [ 1], [-1]], dtype=complex) * s2,
                    3:  np.array([[1], [-1j],[-1], [ 1j]], dtype=complex) * s2,
                    4:  np.array([[1], [ 1], [ 1j],[ 1j]], dtype=complex) * s2,
                    5:  np.array([[1], [ 1j],[ 1j],[-1]], dtype=complex) * s2,
                    6:  np.array([[1], [-1], [ 1j],[-1j]], dtype=complex) * s2,
                    7:  np.array([[1], [-1j],[ 1j],[ 1]], dtype=complex) * s2,
                    8:  np.array([[1], [ 1], [-1j],[-1j]], dtype=complex) * s2,
                    9:  np.array([[1], [ 1j],[-1j],[ 1]], dtype=complex) * s2,
                    10: np.array([[1], [-1], [-1j],[ 1j]], dtype=complex) * s2,
                    11: np.array([[1], [-1j],[-1j],[-1]], dtype=complex) * s2,
                    12: np.array([[1], [ 1], [-1], [-1]], dtype=complex) * s2,
                    13: np.array([[1], [ 1j],[-1], [-1j]], dtype=complex) * s2,
                    14: np.array([[1], [-1], [-1], [ 1]], dtype=complex) * s2,
                    15: np.array([[1], [-1j],[-1], [ 1j]], dtype=complex) * s2,
                },
                2: {
                    0: np.array([[1, 0], [0, 1], [1, 0], [0,-1]], dtype=complex) * s2,
                    1: np.array([[1, 0], [0, 1], [1j,0], [0,-1j]], dtype=complex) * s2,
                    2: np.array([[1, 1], [1,-1], [1,-1], [1, 1]], dtype=complex) * s8,
                    3: np.array([[1, 1], [1,-1], [1j,-1j],[1j,1j]], dtype=complex) * s8,
                    4: np.array([[1, 0], [0, 1], [-1,0], [0, 1]], dtype=complex) * s2,
                    5: np.array([[1, 0], [0, 1], [-1j,0],[0, 1j]], dtype=complex) * s2,
                    6: np.array([[1, 1], [1,-1], [-1,1], [-1,-1]], dtype=complex) * s8,
                    7: np.array([[1, 1], [1,-1], [-1j,1j],[-1j,-1j]], dtype=complex) * s8,
                },
                3: {
                    0: np.array([[1,0,0],[0,1,0],[0,0,1],[1,0,0]], dtype=complex) * s3,
                    1: np.array([[1,0,0],[0,1,0],[0,0,1],[0,1,0]], dtype=complex) * s3,
                    2: np.array([[1,0,0],[0,1,0],[0,0,1],[0,0,1]], dtype=complex) * s3,
                },
                4: {
                    0: np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]], dtype=complex) * s2,
                }
            }
        }
        
        if n_tx_antennas not in CODEBOOK:
            raise ValueError(f"Codebook not defined for n_tx_antennas={n_tx_antennas}")
        
        if n_layers not in CODEBOOK[n_tx_antennas]:
            raise ValueError(f"Codebook not defined for n_layers={n_layers} with n_tx_antennas={n_tx_antennas}")
        
        if pmi not in CODEBOOK[n_tx_antennas][n_layers]:
            raise ValueError(f"Codebook not defined for pmi={pmi} with n_layers={n_layers} and n_tx_antennas={n_tx_antennas}")
        
        W = CODEBOOK[n_tx_antennas][n_layers][pmi]
        
        print(f"Selected precoding matrix W for n_tx_antennas={n_tx_antennas}, n_layers={n_layers}, pmi={pmi} with shape {W.shape} (n_tx_antennas, n_layers)")
        
        return W
    
    def compute_precoded_symbols(self, layer_mapped_symbols):
        """
        Precoding takes your layer-mapped symbols and multiplies them by a precoding matrix W to map them onto physical antenna ports.
        The goal is to steer the signal toward the UE and make the layers as separable as possible at the receiver.
        
        W = CODEBOOK[n_tx_antennas][n_layers][pmi]
        transmitted = W @ layers
        
        W = (n_tx_antennas, n_layers)
        layer_mapped_symbols = (n_layers, n_sym_per_layer)
        
        precoded_symbols = W @ layer_mapped_symbols  # shape (n_tx_antennas, n_sym_per_layer)
        """
        
        n_tx_antennas = self.n_tx_antennas
        n_layers = self.n_layers
        pmi = self.pmi
        
        W = self.compute_pre_coding_matrices(n_layers, n_tx_antennas, pmi)
        
        precoded_symbols = W @ layer_mapped_symbols
        
        print(f"Precoded symbols shape: {precoded_symbols.shape} (n_tx_antennas, n_sym_per_layer)")
        
        return precoded_symbols
        
    def compute_dmrs_symbols(self, slot_number=0, symbol_number=2, n_scid=0):
        """
        Generates Type 1 DMRS sequence for one antenna port.
        TS 38.211 §7.4.1.1

        n_prb        : number of allocated PRBs
        slot_number  : slot index within the frame (mu = 0, there are 10 slots per frame, so slot_number ranges from 0 to 9)
        symbol_number: OFDM symbol index carrying DMRS (typically 2) (ranges from 0 to 13 for normal CP)
        n_id         : DMRS scrambling ID (0-65535, typically cell ID or PCI)
        n_scid       : scrambling identity 0 or 1 (default 0)
        
        1 CDM group = 6 REs per RB (Type 1 DMRS, subcarriers 0,2,4,6,8,10 - Type 1 DMRS, all even subcarriers used)
        2 CDM groups = 12 REs per RB
        What's most common in practice:
            For a single layer or 2 layers — 1 CDM group (6 REs) is typical because you only need one CDM group to carry the DMRS ports for those layers.
            For 3 to 4 layers — 2 CDM groups (12 REs) because you need more orthogonal ports.
            
        12 subcarriers * 14 symbols = 168 REs per PRB total
        168 - 12 (minimum overhead) = 156 maximum data REs
        
        The spec enforces a minimum overhead of 12 REs per PRB regardless of actual configuration.
        This is a conservative floor — it ensures you never overestimate how many REs are available for data.
        
        So the cap of 156 was designed around the 2 CDM group case.
        With 1 CDM group you'd theoretically have 162 REs available but the spec pessimistically caps you at 156 to account for other overhead like PT-RS, CSI-RS, or guard symbols that may or may not be present.
        
        DMRS = f(n_prb, slot_number, symbol_number, n_id, n_scid)
        
        DMRS is a long sequence that is sent over the allocated DMRS REs.
        """
        
        n_prb = self.n_prb
        n_id = self.n_ID

        # Step 1 — compute c_init (TS 38.211 §7.4.1.1.1)
        c_init = (2**17 * (14 * slot_number + symbol_number + 1) * (2 * n_id + 1) + 2 * n_id + n_scid) % (2**31)

        # Step 2 — generate Gold sequence of length 2 * self.number_of_dmrs_symbols * n_prb
        # 6 or 12 DMRS subcarriers per PRB, each needs 2 bits for QPSK mapping
        length = 2 * self.number_of_dmrs_symbols * n_prb
        seq = self.gold_sequence_generator(c_init, length)

        # Step 3 — map to complex DMRS symbols (QPSK-like)
        # r(m) = (1/sqrt(2)) * (1 - 2*c(2m)) + j*(1/sqrt(2)) * (1 - 2*c(2m+1))
        c_even = seq[0::2]   # bits 0, 2, 4, ...
        c_odd  = seq[1::2]   # bits 1, 3, 5, ...
        dmrs_symbols = (1/np.sqrt(2)) * ((1 - 2*c_even) + 1j*(1 - 2*c_odd))
        
        print(f"Generated {len(dmrs_symbols)} DMRS symbols for n_prb={n_prb}, slot_number={slot_number}, symbol_number={symbol_number}, n_id={n_id}, n_scid={n_scid}")

        return dmrs_symbols
    
    def compute_resource_grid_map(self, precoded_symbols, dmrs_symbols, dmrs_symbol_index=2):
        """
        precoded_symbols : (n_ports, total_data_symbols)
        dmrs_symbols     : (number_of_dmrs_symbols * n_prb,) complex
        n_prb            : number of PRBs
        n_sym            : number of OFDM symbols (14 for normal CP)
        n_ports          : number of antenna ports
        dmrs_symbol_index: which OFDM symbol carries DMRS (default 2)

        
        returns grid: (n_tx_antennas, 12*n_prb, n_sym)
        
        The filling order doesn't matter for the OFDM modulator.
        The OFDM TX just takes whatever is in the grid and runs an IFFT column by column (one IFFT per OFDM symbol). It doesn't care what order you filled the grid.
        What does matter is consistency between TX and RX:
            Whatever RE positions you put data into on the TX side, the RX must extract from those exact same positions
            Whatever order you serialize symbols into the grid, you must deserialize in the same order on the RX side to recover the correct bit sequence

        The spec defines frequency-first order (fill all subcarriers of a symbol before moving to the next symbol) as the standard mapping order. As long as both sides agree, the actual order is just a convention.
        """
        
        num_subcarriers = 12 * self.n_prb
        
        #grid initialized with zeros, shape (n_tx_antennas, num_subcarriers, n_sym)
        #for each antenna, we will fill in the precoded symbols and DMRS symbols according to the mapping rules for one PRB allocation
        grid = np.zeros((self.n_tx_antennas, num_subcarriers, self.n_sym), dtype=complex)
        
        #precode_symbols shape: (n_tx_antennas, total_data_symbols)
        
        #dmrs_symbols shape: (number_of_dmrs_symbols * n_prb,)
        
        for antenna in range(self.n_tx_antennas):
            data_symbol_index = 0
            dmrs_symbol_index_in_prb = 0
            
            num_dmrs_filled = 0
            num_data_filled = 0

            
            for sym in range(self.n_sym):
                for sc in range(num_subcarriers): #frequency-first mapping
                    
                    if (sym == dmrs_symbol_index) and (sc % (12/self.number_of_dmrs_symbols) == 0):
                        
                        #This RE is used for DMRS sc%2=0 for 1 CDM group (6 REs), sc%1=0 for 2 CDM groups (12 REs)
                        grid[antenna, sc, sym] = dmrs_symbols[dmrs_symbol_index_in_prb]
                        
                        dmrs_symbol_index_in_prb += 1
                        num_dmrs_filled += 1
                        
                    elif data_symbol_index < len(precoded_symbols[antenna, :]):
                        
                        #This RE is used for data
                        grid[antenna, sc, sym] = precoded_symbols[antenna, data_symbol_index]
                        
                        data_symbol_index += 1
                        num_data_filled += 1
                    else:
                        #No more symbols to fill, leave as zero
                        #When number_of_dmrs_symbols = 6, the num_RE for data is still capped at 156,
                        # so 6 symbols in every PRB will be left unused even if we have more precoded symbols to fill.
                        #This is because the spec enforces a minimum overhead of 12 REs per PRB regardless of actual configuration,
                        # to account for other overhead like PT-RS, CSI-RS, or guard symbols that may or may not be present.
                        pass
                    
            print(f"Antenna {antenna}: Filled {num_data_filled} data symbols and {num_dmrs_filled} DMRS symbols into the resource grid.")
                    
        print(f"Filled resource grid with precoded symbols and DMRS symbols. Grid shape: {grid.shape} (n_tx_antennas, num_subcarriers, n_sym)")
        
        return grid
        
        
        
        
        
        
    
        
        
        
        
    