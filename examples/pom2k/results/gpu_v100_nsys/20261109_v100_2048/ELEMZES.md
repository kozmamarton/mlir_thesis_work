# pom2k kernelek V100-on: MLIR („new”) vs. natív CUDA

**Kérdés:** melyik MLIR kernel gyorsabb, melyik lassabb a kézzel írt CUDA referenciánál, és miért?
Megnézzük a memóriaforgalmat (melyik tömböt hányszor olvassuk/írjuk, mit lehet eliminálni),
a regiszterhasználatot és a hoston töltött időt is.

## 1. Mérési környezet

| | |
|---|---|
| GPU | Tesla V100-PCIE-16GB (sm_70, ~900 GB/s elméleti HBM2 sávszélesség) |
| Méret | 2048 × 2048 × 20 (egy 3D float tömb ≈ 335 MB, egy 2D ≈ 16,8 MB) |
| Mérés | `run_all_benchmarks.sh --target gpu_v100 --samples 30 --skip-apply`, medián, hoston mért falióra-idő egy hívásra |
| Profilozás | nsys (10 minta) → kernelidők, launch-ok, regiszterek; SASS-elemzés (`cuobjdump`) → LDG/STG utasítások |
| Helyesség | mind a 31 kernel **PASS**, minden kimeneti tömb bitre azonos old / new / CUDA között |

**Változatok:**
- **old** = a pipeline a nem konzervatív fúziós pass nélkül;
- **new** = minden saját pass (`reinterpret-flat-array-access`, `affine-loop-fusion-non-conservative`,
  `affine-scalrep-distinct-roots`, `scf-sink-into-nested-parallel`, `scf-offload-host-loops`,
  `scf-gpu-coalesced-tiling`);
- **cuda** = a C forrás 1:1 fordítása: minden ciklusfészek külön kernel, fúzió nincs, `__restrict__` nincs.

> Megjegyzés: a `compare/new` fájlok a fúziós pass-szal készültek. Az `apply_loop_fusion_pom2k.sh`-ban
> ez a pass jelenleg ki van kommentezve, ezért újragenerálás után a new megegyezne az olddal.
> Ezért a mérés a commitolt fájlokon fut (ellenőrizve: a pass visszakapcsolásával 33/33 fájl bitre azonos).

**Rangsor:** `speedup = cuda_ms / new_ms` (> 1: az MLIR gyorsabb). Az `ext_etf_update_` kimaradt.
A harness szelektorértékeivel egyik változat sem indít kernelt (nsys: 0 launch), a 0,02 ms tisztán hívási overhead.

## 2. Eredmények röviden

| | kernel | old ms | new ms | cuda ms | **new vs cuda** | GPU kernelidő new / cuda (ms) | launch new / cuda |
|---|---|---:|---:|---:|---:|---:|---:|
| 🟢 1 | uaf | 0,507 | 0,386 | 0,477 | **1,24×** | 0,363 / 0,468 | 1 / 2 |
| 🟢 2 | vaf | 0,501 | 0,385 | 0,476 | **1,24×** | 0,364 / 0,468 | 1 / 2 |
| 🟢 3 | advq | 10,54 | 9,28 | 10,74 | **1,16×** | 9,31 / 10,75 | 2 / 3 |
| 🟢 4 | updeta_t_s | 4,03 | 4,03 | 4,22 | **1,05×** | 4,01 / 4,19 | 1 / 1 |
| 🟢 5 | update_turbulane | 4,03 | 4,03 | 4,22 | **1,05×** | 4,01 / 4,21 | 1 / 1 |
| 🔴 1 | bcond_1 | 0,112 | 0,112 | 0,077 | **0,69×** | 0,068 / 0,067 | 3 / 3 |
| 🔴 2 | bcond_2 | 0,205 | 0,202 | 0,152 | **0,75×** | 0,136 / 0,136 | 3 / 3 |
| 🔴 3 | aam | 2,50 | 2,52 | 1,96 | **0,78×** | 2,50 / 1,96 | 1 / 1 |
| 🔴 4 | dens | 2,23 | 2,23 | 1,91 | **0,86×** | 2,19 / 1,89 | 1 / 1 |
| 🔴 5 | apply_filter | 0,816 | 0,819 | 0,728 | **0,89×** | 0,626 / 0,630 | 4 / 4 |

(Holtversenyben a 6. hely: advu, 1,045×. Röviden a 5.3 pontban.)

**Az eredmények három okra vezethetők vissza:**

1. **Kevesebb memóriaforgalom → gyorsabb.**
   - Fúzió: uaf, vaf, advq. Itt a nyereség a saját pass-okból jön, az old ≈ CUDA.
   - Redundáns load/store-ok eliminálása: updeta_t_s, update_turbulane. Ez már az alap MLIR pipeline-ban
     is megvan (old = new), mert a különböző memref argumentumokat nem-aliasnak tekinti, a CUDA referencia viszont
     `__restrict__` nélkül aliasingot kell feltételezzen.
2. **Hívásonkénti host-overhead → lassabb a kis kerneleknél** (bcond_1, bcond_2, apply_filter).
   - A GPU-n töltött idő **azonos**, a különbség teljes egészében a hoston keletkezik.
   - Az MLIR runtime **minden egyes launch** köré `StreamCreate → Launch → StreamSynchronize → StreamDestroy`-t generál.
   - A CUDA referencia aszinkron indít, és csak egyszer szinkronizál.
3. **Drágább címszámítás → lassabb a számításigényes kerneleknél** (aam, dens).
   - Ugyanannyi memóriautasítás.
   - Az MLIR 64 bites `index` aritmetikával, dinamikus stride-okkal és pontonként külön címregiszterrel számol.
   - Ez sokkal több egész utasítást és több regisztert jelent.

A lassú ötösből **egyiket sem a saját pass-ok rontják** (old ≈ new mindegyiknél). Ezek a lowering és a runtime
gyengeségei, nem a fúzióé.

---

## 3. A Top 5 – ahol az MLIR gyorsabb

### 3.1 uaf és vaf (1,24×)
*A külső (2D) mód sebességét (ua/va) lépteti előre: egy nagy stencil-kifejezés, majd egy normáló lépés.*

**Mi történik?** A C kódban két egymás utáni 2D ciklus van. Az első kiszámolja `uaf`-ot, a második
ugyanabban a pontban visszaolvassa és felülírja.
- A CUDA referencia ezt 1:1 két kernelként futtatja.
- A new változatban a fúzió egy kernelt csinál, így `uaf` köztes értéke **regiszterben marad**.
- Emellett az `aru`, `elb`, `elf` tömböket, amelyeket mindkét ciklus olvas, csak egyszer kell betölteni.

**Tömbforgalom (2D tömb-átfutás):**

| | olvasás | írás | összesen |
|---|---:|---:|---:|
| CUDA (2 kernel) | 20 | 2 | **22** |
| new (1 kernel) | 16 | 1 | **17** (−23 %) |

- **Eliminált:** `uaf` (ill. `vaf`) egy írása + egy visszaolvasása, valamint `aru`, `elb`, `elf` második olvasása.
- **Maradék:** csak valódi bemenetek és egy kimenet maradt, további tömb nem eliminálható.

**Miért lesz ettől gyorsabb?** Mindkét változat a sávszélesség-plafonon fut:
- new: 285 MB / 0,363 ms ≈ **786 GB/s**;
- CUDA: 369 MB / 0,468 ms ≈ **789 GB/s**.

A kernelidő tehát pontosan a mozgatott bájtokkal arányos: −23 % bájt → −22 % idő.
Egy launch-csal kevesebb is van, de ez itt másodlagos.

**Regiszterek / utasítások:**
- A fuzionált kernel 32 regisztert használ (CUDA: 32 + 24, ill. 40 + 22), spill nincs, az occupancy 100 %.
- SASS-szinten: new 27 LDG + 1 STG; CUDA 33 LDG + 2 STG.

### 3.2 advq (1,16×)
*A turbulens mennyiségek (q2, q2l) advekciója: horizontális fluxus, diffúzió, majd vertikális advekció és időléptetés.*

**Mi történik?** Három ciklusfészek van:
1. `xflux`/`yflux` = advektív fluxus;
2. ugyanez `-=` diffúzió, majd `*=` skálázás;
3. `qf` a fluxusok divergenciájából.

Az 1. és 2. fészek pontonként függ egymástól, így a fúziós pass összevonta őket. A 3. fészek viszont
`xflux(i+1)` és `yflux(j+1)` értéket olvas (szomszédos pont), ezért ott a fúzió nem triviális.

**Tömbforgalom (3D tömb-átfutás):**

| | kernel 1 | kernel 2 | kernel 3 | összesen |
|---|---|---|---|---:|
| CUDA | 3 olv. + 2 ír. | 4 olv. + 2 ír. (RMW) | 5 olv. + 1 ír. | **17** |
| new | 5 olv. + 2 ír. (1+2 fuzionálva) | – | 5 olv. + 1 ír. | **13** (−24 %) |

- **Eliminált:** `xflux` és `yflux` köztes kiírása és visszaolvasása (2 írás + 2 olvasás).
- **Duplán írt `qf`:** a CUDA `qf`-ot kétszer írja (aliasing miatt), a new egyszer.
- **Még eliminálható:** `xflux`/`yflux` valójában munkatömbök, a kernel után halottak. Ha a 3. fészekbe
  is befuzionálnánk őket **újraszámolással** (minden szál kiszámolja a fluxust (i,j), (i+1,j), (i,j+1)-ben),
  akkor **13 → 9** átfutás lenne. Ennek ára kb. háromszoros fluxusszámítás, és az, hogy a két tömb nem lenne
  kimenet (a harness most kimenetként ellenőrzi őket).

**Kernelidők (nsys):**
- A fuzionált kernel **5,40 ms**, szemben a CUDA két kernelének 2,60 + 4,32 = **6,92 ms**-ával.
- A 3. kernel nagyjából egyforma (3,91 vs 3,83 ms; az MLIR itt kicsit lassabb, lásd a címszámítást a 4.3 pontban).

**Regiszterek:**
- A fuzionált kernel 40 regiszteres (CUDA: 24 és 38), ami 75 % elméleti occupancy-t jelent 100 % helyett.
- A fúzió nyeresége ezt bőven ellensúlyozza.
- SASS: fuzionált new 30 LDG + 2 STG, a CUDA két kernele együtt 42 LDG + 6 STG.

### 3.3 updeta_t_s és update_turbulane (1,05×)
*Időszűrő (Asselin) és időszint-rotáció: t, s (ill. q2, q2l) simítása, majd `tb ← t`, `t ← uf` csere.*

A két kernel szerkezete azonos, ezért együtt tárgyaljuk.

**Mi történik?** Egyetlen pontonkénti kernel, hat utasítással a cikluson belül:

```c
t  = t + 0.5*smoth*(uf + tb - 2*t);   s = ...;
tb = t;  t = uf;  sb = s;  s = vf;
```

**A különbség az aliasing.** A CUDA referencia pointerei nem `__restrict__`-ek, ezért az nvcc-nek
feltételeznie kell, hogy `t`, `tb`, `s`, `sb`, `uf`, `vf` átfedhet. Emiatt:
- minden írás után újra betölti az érintett értékeket;
- `t`-t és `s`-t **kétszer** írja ki.

Az MLIR oldalon a különböző memref argumentumok különállónak számítanak, ezért a store→load
továbbítás már az alap pipeline-ban (mem2reg + affine-scalrep) megtörténik. Ezért old = new.

| | LDG / szál | STG / szál | regiszter |
|---|---:|---:|---:|
| CUDA | 12 | 6 | 22 |
| MLIR (old = new) | **7** | **4** | 32 |

A 7 load + 4 store az elméleti minimum: 6 tömb + `smoth` olvasása, 4 tömb írása.

**Miért csak 5 %?**
- A DRAM-forgalom nagyjából ugyanaz (10 × 335 MB), mert a felesleges újraolvasások L1/L2 találatok,
  a dupla írásokat pedig az L2 összevonja.
- A new **838 GB/s**-t ér el, a CUDA **800 GB/s**-t; mindkettő a plafon közelében van.
- A nyereség a kevesebb memóriautasításból és a rövidebb függőségi láncból jön.

**Mi lenne még eliminálható?** A kernelen belül semmi. Hívói szinten viszont `t ← uf` és `s ← vf` puszta
másolás (időszint-rotáció). Pointercserével kiváltható lenne, ami **2 olvasást + 2 írást** (a forgalom 40 %-át)
spórolná meg. Ez viszont interprocedurális, a kernel határán túli optimalizáció.

> Figyelem: az MLIR előnye a „különböző argumentum ≠ alias” feltevésen múlik. A pom2k hívási helyein ez nem
> mindig igaz (pl. advave-ben `curv2d == tps`, profq-ban egyes tömbök kétszer vannak átadva), ott ez a
> transzformáció hibás eredményt adhat.

---

## 4. Az alsó 5 – ahol az MLIR lassabb

### 4.1 bcond_1 (0,69×) és bcond_2 (0,75×)
*Peremfeltételek: a szélső sorok/oszlopok beállítása (bcond_1: elf másolása; bcond_2: radiációs perem
ua/va-ra), majd maszkolás a teljes 2D rácson.*

**A GPU-n nincs különbség.** Ugyanaz a 3 kernel fut mindkét oldalon, és a kernelidők megegyeznek:

| | bcond_1 kernelidő | bcond_2 kernelidő |
|---|---:|---:|
| new | 0,068 ms | 0,136 ms |
| CUDA | 0,067 ms | 0,136 ms |

A load/store-szám is gyakorlatilag azonos. A bcond_2 peremkerneleiben az MLIR még kevesebbet is ír
(5 STG vs 7), mert a `uaf = ramp * uaf` újraírását összevonja.

**A különbség a hívás körül keletkezik.** A lowerelt LLVM IR-ben minden `gpu.launch_func` így néz ki:

```
mgpuModuleGetFunction → mgpuStreamCreate → mgpuLaunchKernel → mgpuStreamSynchronize → mgpuStreamDestroy
```

A CUDA referencia ezzel szemben 3 aszinkron launch-ot ad ki, és a végén egyetlen `cudaDeviceSynchronize`-t hív.

| (nsys, ms) | falióra | ebből GPU kernel | **host overhead** | GPU üresjárat a kernelek között |
|---|---:|---:|---:|---:|
| bcond_1 new | 0,128 | 0,068 | **0,060** | 0,037 |
| bcond_1 CUDA | 0,083 | 0,067 | 0,016 | 0,004 |
| bcond_2 new | 0,268 | 0,136 | **0,132** | 0,062 |
| bcond_2 CUDA | 0,176 | 0,136 | 0,040 | 0,007 |

Ez nagyjából **+15–30 µs launch-onként**. Ha egy függvény csak ~0,1 ms GPU-munkát végez, ez 30–50 % lassulás.

- **Tömbelimináció:** nincs mit eliminálni (in-place peremfeltétel).
- **Fúzióval:** a perem- és maszkoló kernel egy kernellé vonható lenne (a peremszálak előbb a peremértéket
  számolják, majd maszkolnak). Ehhez a sarokpontok sorrendjére figyelni kell.
- **Egyszerűbb megoldás:** a launch-ok aszinkron láncolása (egy stream, egy szinkronizáció a végén). Ez önmagában
  megszüntetné a különbség nagy részét. Erre irányul a folyamatban lévő `GpuAsyncLaunchChain` pass is.

### 4.2 apply_filter (0,89×)
*Időszűrő a külső mód változóira (ua, va, el), feltételesen (`vamax < vmaxl`), utána az egf/utf/vtf
akkumulátorok frissítése.*

- **GPU-n azonos:** 4 kernel mindkét oldalon, a kernelidők összege 0,626 vs 0,630 ms, a regiszterek és a
  load/store-ok is gyakorlatilag azonosak.
- **A különbség:** a fenti host-overhead. 4 launch esetén ez kb. 0,19 ms a CUDA 0,10 ms-ával szemben.
- **Unified-memory laphibák:** mindkét változat a hoston olvassa a `vamax`/`vmaxl` (ill. `iext`/`isplit`)
  szelektorokat, ami UM-laphibát okoz (nsys: 3 fault/hívás). Ez mindkét oldalon zajt visz a mérésbe.
- **Kihagyott lehetőség, nem fuzionált:**
  - `egf += el*ispi` pontonkénti, és ugyanazon a rácson fut, mint az első kernel, tehát triviálisan
    befuzionálható lenne (`el` regiszterben van).
  - `utf`/`vtf` `d(i-1,j)`-t ill. `d(i,j-1)`-et olvas. De `d = h + elf` olcsón újraszámolható, így
    **mind a 4 kernel egybe vonható**.
  - Ez kb. 4 tömb-visszaolvasást (el, ua, va, d) és 3 launch-ot spórolna meg.
  - A fúzió most valószínűleg azért marad el, mert a három ciklus egy `scf.if` (`iext != isplit`) belsejében
    van, és eltérőek a határaik (i = 1.., j = 1..).

### 4.3 aam (0,78×)
*A Smagorinsky-féle horizontális viszkozitás: pontonkénti stencil sebességgradiensekből, egy `sqrt`-tal és sok osztással.*

**A memóriaoldal teljesen azonos:**
- egyetlen kernel, 14 LDG + 1 STG per szál mindkét oldalon;
- nincs eliminálható tömb: az `aam` a kimenet, `u`, `v`, `dx`, `dy` valódi bemenetek.

**A GPU-kernel valóban lassabb:** 2,50 ms vs 1,96 ms. Effektív sávszélességben ≈ 400 GB/s vs ≈ 505 GB/s,
vagyis a kernel **nem** sávszélesség-korlátos, hanem utasítás- és latencia-korlátos.
Itt tehát minden extra utasítás számít.

| SASS (per szál) | MLIR | CUDA |
|---|---:|---:|
| összes utasítás | 398 | 254 |
| IMAD / IADD3 / LEA | 102 / 55 / 33 | 29 / 14 / 3 |
| 64 bites carry (`IADD3.X`, `LEA.HI.X`) | 16 + 16 | 0 |
| különálló címregiszter a 14 load-hoz | 14 | 7 (`[R+0x4]`, `[R-0x4]` offsetekkel) |
| regiszter | **38** | 26 |
| elméleti occupancy | **75 %** | 100 % |

**Ok:**
- Az MLIR `index` típusa 64 bites.
- A memref-ek dinamikus stride-dal (`strided<[?, ?, 1]>`) érkeznek a kernelbe.
- Minden `u[k][j][i+1]`-szerű hozzáférés saját 64 bites címszámítást kap.

Az nvcc 32 bites `int` indexekkel dolgozik. Felismeri, hogy `u(i+1,j,k)` és `u(i,j,k)` 4 bájtra van egymástól,
ezért közös bázisregisztert és immediate offsetet használ.

A sok extra regiszter miatt az occupancy is visszaesik: 38 regiszter → 40-re kerekítve → SM-enként 6 blokk 8 helyett.

### 4.4 dens (0,86×)
*A tengervíz sűrűségének állapotegyenlete (UNESCO): hőmérséklet- és sótartalom-polinom, egy `powf(|sr|, 1.5)`-tel.*

**A memóriaoldal azonos:** 7 LDG + 1 STG mindkét oldalon, és nincs eliminálható tömb.
A kernel erősen számításigényes: ~150 lebegőpontos utasítás per pont.

| SASS (per szál) | MLIR | CUDA |
|---|---:|---:|
| FFMA / FMUL / FADD / MUFU | 46 / 41 / 40 / 6 | 46 / 41 / 38 / 6 |
| IMAD + IADD3 + LEA | **97** | 36 |
| F2F (f32↔f64 konverzió) + FP64 utasítás | **2 + 1** | 0 |
| regiszter | 30 | 24 |

A GPU-kernel 2,19 ms vs 1,89 ms. Két ok van:
1. **Ugyanaz a címszámítási többlet, mint az aam-nél.** Az occupancy itt nem romlik (30 regiszter → 32, még 100 %),
   de a számításigényes kernelben a +60 egész utasítás közvetlenül időt jelent.
2. **`fabs` kétszeres pontossággal.** A C forrásban a `fabs(sr)` a `double` változat. A Polygeist ezt hűen
   `extf → absf f64 → truncf` láncként fordítja, és ez a SASS-ban is megmarad.
   A CUDA-ban a `fabs(float)` overload a float változatot hívja.
   Javítás: a forrásban `fabsf`, vagy egy egyszerű `truncf(absf(extf x)) → absf x` minta-átírás.

---

## 5. Összefoglaló táblák

### 5.1 Tömbök, memóriaforgalom, elimináció

| kernel | eliminált a new-ban | még eliminálható | átfutás (CUDA → new) |
|---|---|---|---|
| uaf / vaf | `uaf`/`vaf` köztes írás + visszaolvasás; `aru`, `elb`, `elf` dupla olvasása | – | 22 → 17 (2D) |
| advq | `xflux`, `yflux` köztes írás + olvasás; `qf` dupla írása | `xflux`, `yflux` teljesen (újraszámolással) | 17 → 13 (→ 9) (3D) |
| updeta_t_s / update_turbulane | redundáns újraolvasások, `t`/`s` dupla írása (alap pipeline) | `t←uf`, `s←vf` másolás pointercserével (hívói szint) | 10 → 10 (→ 6) (3D) |
| bcond_1 / bcond_2 | (bcond_2: 2 dupla írás) | kernelek összevonása (nem tömb, hanem launch) | ≈ azonos |
| apply_filter | – | `el`, `ua`, `va`, `d` visszaolvasása; 3 launch (teljes fúzió, `d` újraszámolásával) | ≈ azonos |
| aam / dens | – | – (egy kimenet, minden olvasás szükséges) | azonos |

### 5.2 Regiszterhasználat (nsys + cuobjdump; spill egyik kernelben sincs)

| kernel | new | CUDA | megjegyzés |
|---|---|---|---|
| uaf / vaf | 32 | 32+24 / 40+22 | fuzionált kernel, 100 % occupancy |
| advq | 40, 32 | 24, 38, 24 | fuzionált kernel 75 % occupancy |
| updeta_t_s / update_turbulane | 32 | 22 | mindkettő 100 % |
| bcond_1 / bcond_2 | 12–26 | 10–21 | lényegtelen (pici kernelek) |
| aam | **38** | 26 | 75 % vs 100 % occupancy |
| dens | 30 | 24 | mindkettő 100 % |
| apply_filter | 12–32 | 12–32 | azonos |

Általános minta: az MLIR kernelek **6–12 regiszterrel többet** használnak ugyanarra a munkára.
Ennek oka a 64 bites indexek és a memref-leírók (bázis + offset + méretek + stride-ok) kernelparaméterként.

### 5.3 Mellékszál: advu (1,045×, holtverseny az 5. helyen)

- A fúzió itt is nyer: egy 4,87 ms-os kernel a CUDA 3,22 + 2,06 ms-os kettőse helyett.
- Ára: a fuzionált kernel **98 regiszteres**, ami 25 % elméleti occupancy (CUDA: 49 regiszter, 50 %).
- Ez mutatja a fúzió határát: a sok összevont stencil-kifejezés regisztereket fal fel.
- Egy regiszterkorlát (`maxnreg` / launch bounds) vagy kisebb blokk itt valószínűleg tovább gyorsítana.

---

## 6. Következtetések, javaslatok

1. **Ott nyerünk, ahol a fúzió és a scalar replacement memóriaforgalmat spórol** (uaf, vaf, advq, advu).
   - A nyereség arányos a megspórolt tömb-átfutásokkal, mert ezek a kernelek sávszélesség-korlátosak.
   - Ez a saját pass-ok valódi haszna.
2. **A lassulások nem a pass-ok hibái, hanem a lowering és a runtime gyengeségei.** Prioritás szerint:
   - **Aszinkron launch-lánc** (egy stream, egy szinkronizáció): megszünteti a bcond_1, bcond_2 és apply_filter
     hátrányát, és minden többkernelű függvényen spórol 15–30 µs-ot launch-onként.
   - **32 bites indexelés / címszámítás egyszerűsítése** a GPU kernelekben: ez az aam és dens hátrányának fő oka,
     és a regiszterigényt is csökkentené. Lehetséges eszközök:
     - `index-bitwidth=32` a NVVM lowering-ben;
     - statikus stride-ok vagy egyetlen bázispointer;
     - `nsw` / `inbounds` flagek, hogy az LLVM közös bázist + offsetet tudjon képezni.
   - **`fabs` f64 → f32 egyszerűsítés** (dens).
3. **További tömbelimináció lehetséges:**
   - fúzió `scf.if`-en belül és eltérő határokkal (apply_filter);
   - fúzió újraszámolással szomszédos függőség esetén (advq `xflux`/`yflux`);
   - hívói szinten pointercsere az időszint-rotációknál (updeta_t_s, update_turbulane).

## 7. Módszertani megjegyzések

- **Nincs hardveres számláló.** Az ncu nem használható a node-on (`ERR_NVGPUCTRPERM`). Ezért a DRAM-forgalom
  **becslés**: egyedi tömb-átfutások × tömbméret, elosztva az nsys kernelidővel. Ez nem tartalmazza a
  stencil-szomszédok miatti cache-miss többletet.
- **A SASS-számok statikusak**, utasításszámot jelentenek szálanként, nem dinamikus végrehajtást.
  Az elágazások (pl. a `powf` lassú ága) miatt csak tájékoztató jellegűek.
- **Fájlok** ugyanebben a könyvtárban:
  - nyers adatok: `benchmark_summary.txt`, `summary.csv`, `launches.csv`, `sass_static_metrics.csv`, `ir_array_access.csv`;
  - szkriptek: `scripts/` (`profile_one.sh`, `analyze.py`, `static_metrics.py`, `extract_cubin.py`, `arg_access.py`).
