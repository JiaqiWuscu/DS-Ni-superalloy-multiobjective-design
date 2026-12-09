% Reassemble large GitHub-friendly parts into the exact original files.
% Usage (MATLAB R2023b): run('tools/reassemble_large_files.m')
root = fileparts(fileparts(mfilename('fullpath')));
source = fullfile(root,'data');
parts = dir(fullfile(source,'DATA.xlsx.part*'));
if isempty(parts), error('No DATA.xlsx parts found'); end
[~, idx] = sort({parts.name}); parts = parts(idx);
outfile = fullfile(source,'DATA.xlsx');
fout = fopen(outfile,'wb');
if fout < 0, error('Cannot create DATA.xlsx'); end
for k=1:numel(parts)
    fin=fopen(fullfile(source,parts(k).name),'rb');
    if fin < 0, fclose(fout); error('Cannot read part'); end
    while ~feof(fin)
        bytes=fread(fin,2^20,'*uint8');
        if ~isempty(bytes), fwrite(fout,bytes,'uint8'); end
    end
    fclose(fin);
end
fclose(fout);
fprintf('Rebuilt %s\n',outfile);
% Optional: reassemble out-of-fold CSV from header-repeated readable parts.
folder=fullfile(root,'result','CV10_PerOutput');
parts=dir(fullfile(folder,'OOF_Predictions_part*.csv'));
[~,idx]=sort({parts.name});parts=parts(idx);
if ~isempty(parts)
    fout=fopen(fullfile(folder,'OOF_Predictions.csv'),'wb');
    for k=1:numel(parts)
        fin=fopen(fullfile(folder,parts(k).name),'rb');
        if k>1, fgetl(fin); end % skip duplicate header, including line ending
        while ~feof(fin)
            bytes=fread(fin,2^20,'*uint8');
            if ~isempty(bytes), fwrite(fout,bytes,'uint8'); end
        end
        fclose(fin);
    end
    fclose(fout);
    fprintf('Rebuilt OOF_Predictions.csv\n');
end
