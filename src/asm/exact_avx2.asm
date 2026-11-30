; =============================================================================
; exact_avx2.asm -- the inner loop of the AVX2 exact search
;
; Linux x86-64 (nasm -f elf64) and Windows x64 (nasm -f win64). NASM 2.15 or newer.
; One function, exact_avx2_scan(ExactAvx2Scan *), declared in include/exact_avx2.hpp. The C++
; driver (src/exact_avx2.cpp) walks the prefixes s0 < ... < s(k-2); for each one this kernel
; scores every team (prefix, j), four values of j per pass, one per 64-bit lane of a ymm
; register.
;
; Each lane does the float64 operations of combo::energy() (src/module_1.cpp) in the same
; order, so every energy is bit-identical:
;
;   reward  = 0 + w[s0] + ... + w[s(k-2)] + w[j]
;   penalty = 0 + P[s0][s1] + ... + P[s0][s(k-2)] + P[s0][j]
;               + P[s1][s2] + ... + P[s1][s(k-2)] + P[s1][j]
;               + ...                             + P[s(k-2)][j]
;   energy  = lam * penalty - reward          (the same value as -reward + lam * penalty)
;
; The sums that do not involve j yet, 0 + w[s0..] and 0 + P[s0][s1..], are done once per
; prefix by the driver. The pairs among s1..s(k-2) come after P[s0][j], so they are added
; in every pass (one broadcast each, shared by the four lanes): float addition is not
; associative, so adding them any earlier could change the last bit.
; P[sa][j .. j+3] are four neighbouring floats of row sa, so no gathers are needed.
;
; Only a lane with energy <= best needs more than that one compare; those lanes are then
; handled one by one, lowest j first, with exact_cpu's rule (a lower energy replaces the
; best, an equal one adds a tie). The last 1-3 drugs of a prefix are loaded with a mask, so
; nothing past the arrays is ever read. A NaN energy compares false, as it does in C++.
;
; The instructions are AVX (256-bit float64); the driver asks for an AVX2 CPU, like the
; AVX2 annealer. No fused multiply-add. Only xmm0-xmm5 are used, which neither ABI keeps.
; =============================================================================

bits 64
default rel

%ifidn __OUTPUT_FORMAT__, win64
    %define WIN64_ABI 1
    %define ARG0 rcx
%elifidn __OUTPUT_FORMAT__, elf64
    %define ARG0 rdi
%else
    %error "exact_avx2.asm: assemble with nasm -f elf64 or -f win64"
%endif

; Byte offsets of the ExactAvx2Scan fields.
%define S_W         0       ; const float *w
%define S_ROWS      8       ; const float *const *rows
%define S_TERMS     16      ; const double *terms
%define S_NROWS     24      ; int64_t n_rows           k - 1
%define S_FIRST     32      ; int64_t first
%define S_N         40      ; int64_t n
%define S_REWARD    48      ; double reward
%define S_PENALTY   56      ; double penalty
%define S_LAM       64      ; double lam
%define S_BEST      72      ; double best              in/out
%define S_BEST_LAST 80      ; int64_t best_last        out
%define S_TIES      88      ; uint64_t ties            in/out

; Stack frame (unaligned accesses only, so rsp needs no particular alignment).
%define F_REWARD    0       ; the prefix reward in all four lanes
%define F_PENALTY   32      ; the prefix penalty in all four lanes
%define F_ENERGY    64      ; the four energies of a pass with a candidate
%define FRAME       96

CMP_LE_OQ equ 0x12          ; <=, false for NaN

%ifdef WIN64_ABI
section .rdata rdata align=16
%else
section .rodata align=16
%endif

; 4 dwords from TAIL_MASK + 16 - 4*r give a mask of r leading ones
TAIL_MASK: dd -1, -1, -1, -1, 0, 0, 0, 0

section .text

global exact_avx2_scan

; Register use inside exact_avx2_scan:
;   rbx   the ExactAvx2Scan        r14   w
;   r12   j, the first lane's drug r15   rows
;   r13   n                        rsi   terms
;   rbp   n_rows                   r9d   lanes that exist in the last, partial pass
;   ymm3  lam                      ymm4  best          xmm5  the partial pass's load mask
;   ymm0  reward, then energy      ymm1  penalty       ymm2  scratch
;   rax, rcx, rdx, rdi, r8: scratch

; LOAD4 ymm_dst, [address], masked: four floats as four doubles. With masked = 1, the
; lanes outside xmm5 are not read (they become 0, and their results are ignored).
%macro LOAD4 3
%if %3
    vmaskmovps  xmm2, xmm5, %2
    vcvtps2pd   %1, xmm2
%else
    vcvtps2pd   %1, %2
%endif
%endmacro

; SCORE_PASS masked: the energies of the teams ending in j .. j+3, left in ymm0, and in
; eax one bit per lane whose energy is <= best.
%macro SCORE_PASS 1
    LOAD4       ymm0, [r14 + r12*4], %1
    vaddpd      ymm0, ymm0, [rsp + F_REWARD]        ; prefix reward + w[j]
    vmovupd     ymm1, [rsp + F_PENALTY]             ; 0 + P[s0][s1..s(k-2)]
    test        rbp, rbp
    jz          %%energy                            ; k = 1: no pairs
    mov         rax, [r15]
    LOAD4       ymm2, [rax + r12*4], %1             ; + P[s0][j]
    vaddpd      ymm1, ymm1, ymm2
    mov         rdx, rsi                            ; the next term
    mov         edi, 1                              ; a
%%row:
    cmp         rdi, rbp
    jge         %%energy
    mov         rcx, rbp                            ; pairs (a, b), b = a+1 .. k-2:
    sub         rcx, rdi                            ; n_rows - 1 - a of them
    dec         rcx
    jz          %%last_column
%%term:
    vbroadcastsd ymm2, qword [rdx]
    vaddpd      ymm1, ymm1, ymm2
    add         rdx, 8
    dec         rcx
    jnz         %%term
%%last_column:
    mov         rax, [r15 + rdi*8]
    LOAD4       ymm2, [rax + r12*4], %1             ; + P[sa][j]
    vaddpd      ymm1, ymm1, ymm2
    inc         rdi
    jmp         %%row
%%energy:
    vmulpd      ymm1, ymm1, ymm3                    ; lam * penalty
    vsubpd      ymm0, ymm1, ymm0                    ; - reward
    vcmppd      ymm2, ymm0, ymm4, CMP_LE_OQ
    vmovmskpd   eax, ymm2
%endmacro

; void exact_avx2_scan(ExactAvx2Scan *scan)
exact_avx2_scan:
    push        rbx
    push        rbp
    push        rsi
    push        rdi
    push        r12
    push        r13
    push        r14
    push        r15
    sub         rsp, FRAME

    mov         rbx, ARG0
    mov         r14, [rbx + S_W]
    mov         r15, [rbx + S_ROWS]
    mov         rsi, [rbx + S_TERMS]
    mov         rbp, [rbx + S_NROWS]
    mov         r12, [rbx + S_FIRST]
    mov         r13, [rbx + S_N]
    vbroadcastsd ymm0, qword [rbx + S_REWARD]
    vmovupd     [rsp + F_REWARD], ymm0
    vbroadcastsd ymm0, qword [rbx + S_PENALTY]
    vmovupd     [rsp + F_PENALTY], ymm0
    vbroadcastsd ymm3, qword [rbx + S_LAM]
    vbroadcastsd ymm4, qword [rbx + S_BEST]
    mov         qword [rbx + S_BEST_LAST], -1

.next_pass:
    mov         rax, r13
    sub         rax, r12                            ; drugs left
    jle         .done
    cmp         rax, 4
    jl          .partial_pass
    SCORE_PASS  0
    test        eax, eax
    jnz         .candidates
.advance:
    add         r12, 4
    jmp         .next_pass

.partial_pass:                                      ; rax = 1..3 drugs left
    mov         ecx, eax
    mov         r9d, 1
    shl         r9d, cl
    dec         r9d                                 ; one bit per lane that exists
    lea         rdx, [TAIL_MASK + 16]
    neg         rax
    vmovdqu     xmm5, [rdx + rax*4]
    SCORE_PASS  1
    and         eax, r9d
    jz          .done
                                                    ; fall through; .advance then ends the loop

.candidates:                                        ; eax: lanes <= the best before this pass
    vmovupd     [rsp + F_ENERGY], ymm0
    mov         r8d, eax
.lane:
    bsf         ecx, r8d                            ; lowest j first, exact_cpu's order
    vmovsd      xmm0, qword [rsp + F_ENERGY + rcx*8]
    vucomisd    xmm0, qword [rbx + S_BEST]
    jb          .better
    jne         .lane_done                          ; above a best found earlier in this pass
    inc         qword [rbx + S_TIES]
    jmp         .lane_done
.better:
    vmovsd      qword [rbx + S_BEST], xmm0
    lea         rax, [r12 + rcx]
    mov         [rbx + S_BEST_LAST], rax
    mov         qword [rbx + S_TIES], 1
.lane_done:
    lea         eax, [r8d - 1]
    and         r8d, eax                            ; drop that lane
    jnz         .lane
    vbroadcastsd ymm4, qword [rbx + S_BEST]
    jmp         .advance

.done:
    vzeroupper
    add         rsp, FRAME
    pop         r15
    pop         r14
    pop         r13
    pop         r12
    pop         rdi
    pop         rsi
    pop         rbp
    pop         rbx
    ret

%ifidn __OUTPUT_FORMAT__, elf64
section .note.GNU-stack noalloc noexec nowrite progbits   ; no executable stack
%endif
