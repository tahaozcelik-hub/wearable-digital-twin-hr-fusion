function scen = make_scenario(name, seed)
%MAKE_SCENARIO  Etkinlik parcalarindan olusan kayit senaryosu.
%   act : rest | walk | run | hand | stairs | cycle | drive | desk        amb : indoor | outdoor | dark
%   make_scenario('trial')         sabit deneme senaryosu
%   make_scenario('random', seed)  tekrarlanabilir rastgele senaryo (4-6 parca, parca basina 20-60 s)
%                                  kayitlarin %30'u yalniz hareketsiz etkinliklerden (rest/hand/drive/desk) olusur

switch lower(name)
    case 'trial'
        acts = {'rest','walk','run','rest','hand'};
        durs = [40 40 40 30 30];
        ambs = {'indoor','indoor','outdoor','indoor','indoor'};

    case 'random'
        rs   = RandStream('mt19937ar', 'Seed', 77000 + seed);
        draw = @(items, w) items{find(rand(rs) <= cumsum(w), 1)};
        apool = {'rest','walk','run','hand','stairs','cycle','drive','desk'};
        aw    = [0.17 0.14 0.07 0.20 0.08 0.10 0.10 0.14];
        mpool = {'indoor','outdoor','dark'};        mw = [0.60 0.30 0.10];
        n = randi(rs, [4 6]);
        if rand(rs) < 0.30                          % hareketsiz kayit: gunluk yasamin cogu egzersiz icermez
            aw([2 3 5 6]) = 0;  aw = aw/sum(aw);
        end
        acts = cell(1, n);  prev = '';
        for i = 1:n
            a = draw(apool, aw);
            while strcmp(a, prev), a = draw(apool, aw); end
            acts{i} = a;  prev = a;
        end
        durs = round(20 + 40*rand(rs, 1, n));
        ambs = repmat({draw(mpool, mw)}, 1, n);
        if rand(rs) < 0.4                           % kayit icinde bir kez ortam degisimi
            j = randi(rs, [2 n]);
            ambs(j:end) = {draw(mpool, mw)};
        end

    otherwise
        error('Bilinmeyen senaryo: %s', name);
end
scen.name = name;
scen.seg  = struct('act', acts, 'dur', num2cell(durs), 'amb', ambs);
end
